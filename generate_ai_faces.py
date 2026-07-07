"""
Generate AI face portraits for fine-tuning the deepfake detector.

Uses Stable Diffusion to create diverse synthetic face images.
Saves them directly into the training folder structure.

Usage:
  pip install diffusers accelerate torch transformers
  python generate_ai_faces.py --count 100
"""

import os
import argparse
import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
from pathlib import Path

DEFAULT_PROMPTS = [
    # --- Original prompts (keep for consistency) ---
    "portrait photo of a young woman, natural lighting, high quality, detailed skin texture",
    "portrait photo of a middle-aged man, professional headshot, studio lighting",
    "selfie of a young person outdoors, natural sunlight, casual clothing",
    "portrait of an elderly woman with grey hair, soft lighting, wrinkles visible",
    "headshot of a businessman in suit, corporate portrait, sharp focus",
    "casual portrait of a teenage girl, warm lighting, freckled skin",
    "portrait of a man with beard and glasses, candid expression, natural light",
    "beautiful young woman with curly hair, golden hour lighting, bokeh background",
    "professional headshot of a woman in blazer, neutral background, even lighting",
    "portrait of a child smiling, bright daylight, happy expression",
    "close-up portrait of a man with stubble, dramatic lighting, shallow depth of field",
    "portrait of a woman with natural makeup, soft window light, peaceful expression",
    "headshot of a diverse young man, clean background, professional photography",
    "portrait of an older man laughing, crow's feet visible, warm atmosphere",
    "studio portrait of a young woman with braids, colorful backdrop, fashion lighting",
    "candid portrait of a person reading, natural indoor light, relaxed pose",
    # --- Additional diverse prompts (v3+) ---
    "selfie of a young woman with red hair, freckles, outdoor cloudy day, natural expression",
    "portrait of an elderly man with deep wrinkles, sage expression, dramatic side lighting",
    "photo of a person wearing sunglasses and a baseball cap, outdoor bright sun, casual",
    "film grain portrait of a young man, vintage aesthetic, soft focus, 35mm photography look",
    "close-up face of a person with acne scars, harsh overhead lighting, documentary style",
    "portrait of a baby with wide eyes, soft nursery lighting, innocent expression",
    "candid shot of two people laughing together, restaurant lighting, shallow dof",
    "portrait of a woman in a dimly lit room, single light source from window, moody",
    "headshot of a man with a shaved head and tribal tattoo, intense expression, studio light",
    "photo of a person yawning, unflattering angle, fluorescent office lighting",
    "portrait of a young woman with vitiligo, even lighting, professional photography",
    "close-up of a person with heavy eye makeup and nose ring, alternative style, neon light",
    "portrait of a firefighter in uniform, sweaty face, dramatic red tones",
    "passport photo style headshot, plain white background, neutral expression, even flash",
    "portrait of a person with tears streaming down face, emotional, soft window light",
    "selfie taken in a car selfie, bad lighting from phone screen, night time",
    "portrait of a person wearing a surgical mask, only eyes visible, clinical lighting",
    "photo of a person with food on their face, laughing, messy, candid moment",
    "portrait of a swimmer with wet hair and water droplets, poolside sunlight, sporty",
    "portrait of a person with heterochromia, striking eye color, macro photography",
    "photo of a construction worker with hard hat and dust on face, bright outdoor sun",
    "portrait of a person mid-sneeze, unflattering, candid capture, bright daylight",
    "headshot of a person in a wheelchair, smiling, even lighting, professional setting",
    "close-up portrait after a workout, sweaty skin, flushed face, gym lighting",
    "portrait of a person with a black eye and bruise, dramatic, dim lighting",
    "selfie with a cracked phone screen, partially obscuring face, low quality jpeg",
    "portrait of a person with very shiny oily skin, bright studio lights, unretouched",
    "photo of a person with extreme makeup as a clown, colorful, theatrical lighting",
    "portrait of a person in a hospital bed, tired expression, fluorescent clinical light",
    "video call screenshot showing a face on a laptop, compressed quality, webcam aesthetic",
    "portrait of a person with a bandage over their nose, recovering from surgery, soft light",
    "photo of a person in a rainstorm, wet face and hair, water droplets on skin, moody",
    "portrait of an athlete mid-exertion, grimacing, sweat visible, natural stadium light",
    "close-up of a person with a bloody nose and bruised cheek, dim dramatic lighting",
    "portrait of a person with extremely pale skin and dark circles, gothic aesthetic",
    "photobooth strip style, person making funny faces, harsh flash, overexposed",
    "selfie of a person in a nightclub, colored lights across face, blurry, grain",
    "portrait of an identical twin pair, wearing same clothes, clean background",
    "photo of a person with a cold, red nose, tissues nearby, tired bedroom morning light",
    "headshot with harsh shadows from venetian blinds falling across face, film noir style",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100,
                        help="Number of AI faces to generate")
    parser.add_argument("--output", default="data/train/fake",
                        help="Output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (cuda or cpu)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    existing = len(list(Path(args.output).glob("*.*")))
    start_idx = existing

    print(f"Loading Stable Diffusion XL (this downloads ~7 GB on first run)...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
        variant="fp16" if args.device == "cuda" else None,
        use_safetensors=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(args.device)
    pipe.enable_model_cpu_offload()  # saves VRAM

    torch.manual_seed(args.seed)

    for i in range(args.count):
        prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]

        # Vary negative prompt slightly for diversity
        neg = "cartoon, anime, illustration, painting, drawing, low quality, blurry, distorted face, asymmetric eyes"

        image = pipe(
            prompt=prompt,
            negative_prompt=neg,
            width=768,
            height=768,
            num_inference_steps=15,
            guidance_scale=4.0,
        ).images[0]

        fname = f"aiface_{start_idx + i:04d}.jpg"
        out_path = os.path.join(args.output, fname)
        image = image.resize((512, 512))
        image.save(out_path, quality=92)
        print(f"  [{i+1}/{args.count}] Saved {fname}")

    print(f"\nDone! Generated {args.count} AI faces in: {args.output}")
    print(f"Move some to data/val/fake/ for validation:")
    print(f"  mkdir -p data/val/fake")
    print(f"  mv {args.output}/*.jpg data/val/fake/  # keep some in train")

if __name__ == "__main__":
    main()
