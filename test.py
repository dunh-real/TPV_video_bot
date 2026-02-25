"""
Test for solution 1: CogVideoX
"""

# import torch
# from diffusers import CogVideoXPipeline
# from diffusers.utils import export_to_video

# pipe = CogVideoXPipeline.from_pretrained(
#     "THUDM/CogVideoX-5b",
#     torch_dtype = torch.bfloat16
# )

# # optimize GPU memory
# pipe.enable_model_cpu_offload()
# pipe.vae.enable_tiling()

# prompt = """
# Make a video of batman shaking his head while twerking in a club. The video should be 15 seconds long, with a resolution of 512x512 and a frame rate of 30 frames per second.
# """

# # create video
# video_frame = pipe(
#     prompt = prompt,
#     num_videos_per_prompt = 1,
#     num_inference_steps = 50,
#     num_frames = 30*15,
#     guidance_scale = 6,
#     generator = torch.Generator().manual_seed(42),
# ).frames[0]

# # save video
# export_to_video(video_frame, "output.mp4", fps = 30)


"""
Test for solution 2: Wan22-qx-encoders-gguf
"""

from diffusers import DiffusionPipeline
import torch

# Load WAN 2.2 QX pipeline with quantized text encoder
pipe = DiffusionPipeline.from_pretrained(
    "path/to/wan-2.2-qx",
    text_encoder_path="E:/huggingface/wan22-qx-encoders-gguf/text_encoders/umt5-xxl-encoder-q4-k-m.gguf",
    torch_dtype=torch.float16,
    variant="fp16"
)

# Move pipeline to GPU
pipe = pipe.to("cuda")

# Generate video from text
prompt = "A serene mountain landscape at sunset with flowing clouds"
video_frames = pipe(
    prompt=prompt,
    num_frames=24,
    num_inference_steps=30
).frames

# Save video
save_video(video_frames, "output.mp4", fps=8)
