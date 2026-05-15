# Dataset Setup

## GenImage Subset (Training + In-distribution test)

1. Download from https://github.com/GenImage-Dataset/GenImage
2. Select generators: `stable_diffusion_v_1_4` and `dalle3`
3. Place images in:
   - `data/genimage/real/` — real images (ImageNet)
   - `data/genimage/ai/`   — AI-generated images
4. Recommended: 5000 real + 5000 AI for training, 1000+1000 for test

## FLUX Dataset (Out-of-distribution test)

Generate ~500 images using FLUX.1-schnell on Colab (see notebook Section 0).
Save to `data/flux/ai/`.
Download 500 real images from LAION to `data/flux/real/`.
