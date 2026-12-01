"""Text-to-image stage (Stable Diffusion 3.5 Medium) that feeds the image-to-3D pipeline.

Settings can be changed with environment variables, without editing this file:
    T2I_OFFLOAD=0   keep the whole model on the GPU (faster, needs more free VRAM)
    T2I_USE_T5=1    also load the big T5 text encoder (better with long prompts, ~9 GB more)
"""
import os
import random

import torch
from diffusers import StableDiffusion3Pipeline

MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
USE_T5 = os.environ.get("T2I_USE_T5", "0") == "1"
OFFLOAD = os.environ.get("T2I_OFFLOAD", "1") == "1"

STEPS = 30
GUIDANCE = 4.5
SIZE = 1024

# Added to every prompt so the picture suits the 3D model: one object, plain background.
PROMPT_SUFFIX = (
    ", single object, centered, entire object in frame, plain white background, "
    "soft even studio lighting, product photo"
)
NEGATIVE_PROMPT = (
    "multiple objects, cropped, cut off, text, watermark, busy background, "
    "floor shadow, hands, people"
)


def load_text_to_image():
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = {"torch_dtype": dtype}
    if not USE_T5:
        kwargs.update(text_encoder_3=None, tokenizer_3=None)
    pipe = StableDiffusion3Pipeline.from_pretrained(MODEL_ID, **kwargs)
    if OFFLOAD:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")
    return pipe


def build_prompt(user_prompt):
    return user_prompt.strip().rstrip(".,") + PROMPT_SUFFIX


def generate_image(pipe, user_prompt, seed=-1):
    """Returns (PIL image, seed used). A negative seed means pick a random one."""
    if seed is None or int(seed) < 0:
        seed = random.randint(0, 2**31 - 1)
    seed = int(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = pipe(
        prompt=build_prompt(user_prompt),
        negative_prompt=NEGATIVE_PROMPT,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        height=SIZE,
        width=SIZE,
        generator=generator,
    )
    return result.images[0], seed



def generate_images(pipe, user_prompt, seed=-1, count=4):
    """Makes several pictures in one batch. Returns a list of (PIL image, seed).

    The pictures use consecutive seeds (seed, seed+1, ...), so each one can be recreated.
    """
    count = max(1, int(count))
    if seed is None or int(seed) < 0:
        seed = random.randint(0, 2**31 - 1 - count)
    seed = int(seed)
    seeds = [seed + i for i in range(count)]
    generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
    result = pipe(
        prompt=[build_prompt(user_prompt)] * count,
        negative_prompt=[NEGATIVE_PROMPT] * count,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        height=SIZE,
        width=SIZE,
        generator=generators,
    )
    return list(zip(result.images, seeds))