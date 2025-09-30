import copy
import os
import warnings
from typing import List, Optional, Tuple, Union

import torch
import transformers
import PIL
from accelerate import Accelerator, DistributedType
from accelerate.state import AcceleratorState
from tqdm import tqdm
from transformers import (
    AutoProcessor, 
    AutoConfig, 
    AutoModel, 
    LlavaOnevisionForConditionalGeneration, 
    SiglipVisionModel,
)

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

warnings.filterwarnings("ignore")

from loguru import logger as eval_logger

# Enable TF32 for CUDA
torch.backends.cuda.matmul.allow_tf32 = True


@register_model("llava_onevision_hf")
class LlavaOneVisionHF(lmms):
    """
    LlavaOnevision Model for Hugging Face Transformers: https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf

    Adapted from the InstructBLIP model in lmms_eval/models/instructblip.py

    Example usage:

    accelerate launch --num_processes=8 --main_process_port 12345 --config_file llava_onevision_hf.json -m lmms_eval \
        --model llava_onevision_hf \
        --model_args pretrained=llava-hf/llava-onevision-qwen2-7b-ov-hf \
        --tasks seedbench \
        --batch_size 1 \
        --output_path ./logs/ \
        --log_samples
    """
    is_simple = True

    def __init__(
        self,
        pretrained: str = "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "cuda:0",
        dtype: Optional[Union[str, torch.dtype]] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        is_load_ckpt: int = 0,
        ckpt_path: str = None,
        ckpt_work_dir: str = "",
        ckpt_version: int = 0,
        ckpt_seed: int = 0,
        ckpt_num_steps: int = 0,
        ckpt_model_name: str = "",
        ckpt_training_stage: str = "",
        ckpt_dataset_name: str = "",
        ckpt_num_samples: int = 0,
        ckpt_alignment_loss_weight: float = 0.0,
        ckpt_alignment_loss_type: str = "",
        ckpt_alignment_distance_type: str = "",
        ckpt_num_epochs: int = 0,
        ckpt_lr: float = 0.0,
        ckpt_gradient_clipping: float = 0.0,
        ckpt_effective_batch_size: int = 0,
        **kwargs,
    ) -> None:
        super().__init__()
        # Do not use kwargs for now
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
        else:
            self._device = device
        
        if ckpt_model_name in ["llava_ov_0.5b", "llava_ov_7b"]:
            print(f"Loading model for {ckpt_model_name}. Directly from Hugging Face.", flush=True)
            self._model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                pretrained, 
                device_map=self._device,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )
        elif ckpt_model_name in ["llava_ov_1.5b"]:
            print(f"Loading model for {ckpt_model_name}. Need to construct the model manually.", flush=True)
            language_model_id = "Qwen/Qwen2-1.5B-Instruct"
            config = AutoConfig.from_pretrained("llava-hf/llava-onevision-qwen2-0.5b-ov-hf")
            
            text_config = AutoConfig.from_pretrained(language_model_id)
            text_config.vocab_size = config.text_config.vocab_size
            config.text_config = text_config

            self._model = LlavaOnevisionForConditionalGeneration(config)

            # compute_dtype, torch_dtype = auto_determine_dtype()
            vision_model_id = "google/siglip-so400m-patch14-384"
            vision_model = SiglipVisionModel.from_pretrained(vision_model_id, torch_dtype=torch.bfloat16)
            self._model.model.vision_tower.load_state_dict(vision_model.state_dict(), strict=False) # `strict=False` to skip the last transformer layer of SiglipVisionModel

            language_model_id = "Qwen/Qwen2-1.5B-Instruct"
            self._model.model.language_model = AutoModel.from_pretrained(language_model_id, torch_dtype=torch.bfloat16)

            # Expand token embedding to match the language model 
            vocab_size = config.text_config.vocab_size
            self._model.model.language_model.resize_token_embeddings(vocab_size)
        
        if is_load_ckpt == 1:
            
            if ckpt_training_stage == "multimodal_pretraining":
                training_config_str = f"alignment_{ckpt_alignment_loss_type}-{ckpt_alignment_distance_type}-{ckpt_alignment_loss_weight}-e{ckpt_num_epochs}-lr{ckpt_lr}-bs{ckpt_effective_batch_size}-gradclip{ckpt_gradient_clipping}"
                
                ckpt_dir = os.path.join(
                    ckpt_work_dir, "outputs", f"train_ver{ckpt_version:03d}", f"seed-{ckpt_seed}",
                    f"{ckpt_model_name}", f"{ckpt_dataset_name}-n{ckpt_num_samples}", 
                    training_config_str
                )
            elif ckpt_training_stage == "single_image_instruction_tuning":
                training_config_str = f"train_single_image-e1-lr1e-05-vision_lr2e-06-bs256-gradclip1.0" # TODO: hard-coded for now

                # ckpt_training_config_str = f"ckpt_mid_stage-alignment_{ckpt_alignment_loss_type}-{ckpt_alignment_distance_type}-{ckpt_alignment_loss_weight}-e{ckpt_num_epochs}-lr{ckpt_lr}-bs{ckpt_effective_batch_size}-gradclip{ckpt_gradient_clipping}"
                ckpt_training_config_str = f"ckpt_multimodal_pretraining-alignment_{ckpt_alignment_loss_type}-{ckpt_alignment_distance_type}-{ckpt_alignment_loss_weight}-e{ckpt_num_epochs}-lr{ckpt_lr}-bs{ckpt_effective_batch_size}-gradclip{ckpt_gradient_clipping}"

                ckpt_dir = os.path.join(
                    ckpt_work_dir, "outputs", f"train_single_image_ver{ckpt_version:03d}", f"seed-{ckpt_seed}",
                    ckpt_model_name, training_config_str, f"ckpt-{ckpt_training_config_str}",
                )
            else:
                raise ValueError(f"Invalid ckpt_training_stage: {ckpt_training_stage}")

            ckpt_path = None
            for root, dirs, _ in os.walk(ckpt_dir):
                for directory in dirs:
                    if f"global_step{ckpt_num_steps}" == directory:
                        ckpt_path = os.path.join(root, directory, "mp_rank_00_model_states.pt")
                        break

            if ckpt_path is None:
                raise ValueError(f"Checkpoint with global_step={ckpt_num_steps} not found in {ckpt_dir}")

            print(f"Loading ckpt from {ckpt_path}", flush=True)
            self._model.load_state_dict(torch.load(ckpt_path)["module"])
        else:
            print("Not loading ckpt. Using off-the-shelf weights.", flush=True)

        if ckpt_model_name in ["llava_ov_0.5b", "llava_ov_7b"]:
            print(f"Loading processor for {ckpt_model_name}", flush=True)
            self._processor = AutoProcessor.from_pretrained(pretrained)
        elif ckpt_model_name in ["llava_ov_1.5b"]:
            print(f"Loading processor for {ckpt_model_name}. Need to construct the processor.", flush=True)
            from transformers import AutoTokenizer, AddedToken
            self._processor = AutoProcessor.from_pretrained("llava-hf/llava-onevision-qwen2-0.5b-ov-hf")
            self._processor.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
            new_tokens = [
                AddedToken("<image>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                AddedToken("<video>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
            ]
            self._processor.tokenizer.add_tokens(new_tokens)
        else:
            raise ValueError(f"Processor for model {ckpt_model_name} is not supported.")

        self._model.to(torch.bfloat16)

        self._image_processor = self._processor.image_processor
        self._tokenizer = self._processor.tokenizer
        self._config = self._model.config
        self.model.eval()
        # self.model.tie_weights()
        self.batch_size_per_gpu = int(batch_size)
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [DistributedType.FSDP, DistributedType.MULTI_GPU, DistributedType.DEEPSPEED], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            # If you want to use DistributedType.DEEPSPEED, you have to run accelerate config before using the model
            # Also, you have to select zero stage 0 (equivalent to DDP) in order to make the prepare model works
            # I tried to set different parameters in the kwargs to let default zero 2 stage works, but it didn't work.
            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs = {
                    "train_micro_batch_size_per_gpu": self.batch_size_per_gpu,
                    "train_batch_size": self.batch_size_per_gpu * accelerator.num_processes,
                }
                AcceleratorState().deepspeed_plugin.deepspeed_config_process(must_match=True, **kwargs)
                eval_logger.info("Detected that you are using DistributedType.DEEPSPEED. Make sure you run `accelerate config` and set zero stage to 0")
            if accelerator.distributed_type == DistributedType.FSDP or accelerator.distributed_type == DistributedType.DEEPSPEED:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        
        elif accelerator.num_processes == 1 and device_map == "auto":
            eval_logger.info(f"Using {accelerator.num_processes} devices with tensor parallelism")
            self._rank = 0
            self._world_size = 1
        
        else:
            self.model.to(self._device)
            self._rank = 0
            self._world_size = 1

        # ============================TESTING============================ #
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What are these?"},
                    {"type": "image"},
                ],
            },
        ]
        from PIL import Image
        import requests
        processor = self._processor
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
        image_file = "http://images.cocodataset.org/val2017/000000039769.jpg"
        raw_image = Image.open(requests.get(image_file, stream=True).raw)
        inputs = processor(images=raw_image, text=prompt, return_tensors='pt').to(0, torch.bfloat16)
        output = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        print(processor.decode(output[0], skip_special_tokens=True))
        # ============================TESTING============================ #

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        # we use EOT because end of *text* is more accurate for what we're doing than end of *sentence*
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    def pad_sequence(self, input_ids, batch_first, padding_value):
        if self.tokenizer.padding_side == "left":
            input_ids = [torch.flip(_input_ids, [0]) for _input_ids in input_ids]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=batch_first, padding_value=padding_value)
        if self.tokenizer.padding_side == "left":
            input_ids = torch.flip(input_ids, [1])
        return input_ids

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def tok_encode(self, string: str, left_truncate_len=None, add_special_tokens=None) -> List[int]:
        """ """
        add_special_tokens = False if add_special_tokens is None else add_special_tokens
        encoding = self.tokenizer.encode(string, add_special_tokens=add_special_tokens)
        # left-truncate the encoded context to be at most `left_truncate_len` tokens long
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        metadata = requests[0].metadata
        
        for contexts, doc_to_target, doc_to_visual, doc_id, task, split in [reg.args for reg in requests]:
            visual = doc_to_visual(self.task_dict[task][split][doc_id])
            
            if visual is None or visual == []:
                visual = None
                task_type = "text"
                image_tensor = None
            
            else:
                if "task_type" in metadata and metadata["task_type"] == "video" and "sample_frames" in metadata:  # overwrite logic for video task with multiple static image frames:
                    raise NotImplementedError("Video task with multiple static image frames is not supported yet.")
                
                elif type(visual[0]) == PIL.Image.Image:  # For image, multi-image tasks
                    task_type = "image"
                
                elif type(visual[0]) == str:  # For video task
                    raise NotImplementedError("Video task is not supported yet.")
                
            conversation = self.get_conversation(contexts, visual, task_type)
            inputs = self._processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            
            if type(doc_to_target) == str:
                continuation = doc_to_target
            else:
                continuation = doc_to_target(self.task_dict[task][split][doc_id])

        return res

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def get_conversation(self, prompt, images, prompt_type="generate"):
        # This supports single-/multi-image tasks
        content = []
        if images is not None:
            for image in images:
                content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        
        conversation = [
            {
                "role": "user",
                "content": content,
            },
        ]
        return conversation

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            toks = self.tok_encode(x[0])
            return -len(toks), x[0]

        # we group requests by their generation_kwargs,
        # so that we don't try to execute e.g. greedy sampling and temp=0.8 sampling
        # in the same batch.
        metadata = requests[0].metadata
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        num_iters = len(requests) // self.batch_size if len(requests) % self.batch_size == 0 else len(requests) // self.batch_size + 1
        pbar = tqdm(total=num_iters, disable=(self.rank != 0), desc="Model Responding")
        for chunk in chunks:
            batched_contexts, all_gen_kwargs, batched_doc_to_visual, batched_doc_id, batched_task, batched_split = zip(*chunk)
            task = batched_task[0]
            split = batched_split[0]
            batched_visuals = [batched_doc_to_visual[0](self.task_dict[task][split][ids]) for ids in batched_doc_id]  # [B, N]
            assert self.batch_size_per_gpu == 1, "Do not support batch_size_per_gpu > 1 for now"

            # we assume all gen kwargs in the batch are the same
            # this is safe to assume because the `grouper` object ensures it.
            gen_kwargs = all_gen_kwargs[0]
            if "until" in gen_kwargs:
                gen_kwargs.pop("until")

            conversations = []
            for visual, context in zip(batched_visuals, batched_contexts):
                if visual is None or visual == []:  # for text-only tasks.
                    visual = None
                    task_type = "text"

                else:
                    if "task_type" in metadata and metadata["task_type"] == "video" and "sample_frames" in metadata:  # overwrite logic for video task with multiple static image frames:
                        raise NotImplementedError("Video task with multiple static image frames is not supported yet.")
                    
                    elif type(visual[0]) == PIL.Image.Image:  # For image, multi-image tasks
                        task_type = "image"
                        
                    elif type(visual[0]) == str:  # For video task
                        raise NotImplementedError("Video task is not supported yet.")
                
                conversation = self.get_conversation(context, visual, task_type)
                conversations.append(conversation)
            
            inputs = self._processor.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            # These steps are not in LLaVA's original code, but are necessary for generation to work
            # TODO: attention to this major generation step...
            # preconfigure gen_kwargs with defaults
            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 1024

            if "image_aspect_ratio" in gen_kwargs.keys():
                gen_kwargs.pop("image_aspect_ratio")

            # When do_sample=False, remove sampling-related parameters to avoid warnings
            # These might be in gen_kwargs or in the model's generation_config
            if not gen_kwargs.get("do_sample", False):
                gen_kwargs.pop("temperature", None)
                gen_kwargs.pop("top_p", None)
                gen_kwargs.pop("top_k", None)
            try:
                with torch.inference_mode():
                    cont = self.model.generate(**inputs, **gen_kwargs)

                text_outputs = self.tokenizer.batch_decode(cont, skip_special_tokens=True)
            except Exception as e:
                raise e

            # text_outputs = [text_output.strip() for text_output in text_outputs]
            continuations = []
            for text_output in text_outputs:
                text_output = text_output.strip()
                continuations.append(text_output.split("assistant\n")[-1].strip())

            res.extend(continuations)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), continuations)
            pbar.update(1)
        
        # reorder this group of results back to original unsorted form
        res = re_ords.get_original(res)

        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation for LlavaOneVisionHF")
