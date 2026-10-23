# Image-to-3D Prototype

The pipeline that is set up right now takes in an image file (.png, .jpg, .jpeg), validates that the image is the correct size, correct file and that it can be processed correctly. Once the image passes validation, the image is handed off to the Hunyuan3D-2mini model to generate a 3D mesh. This newly created mesh is then run through a mesh check to remove stray fragments, make sure it is watertight and does not extend beyond the max parameters. If the mesh passes the check, then the STL file is exported back to the user. 

## Requirements

- USU network or VPN, plus an account on the DIRECT Lab HPC cluster
- A GPU node. The model won't run on the login node.
- Python 3.11 and conda

## Setup (one-time)

1. Log in to the cluster:
```
ssh -i <path-to-private-key> <your-a-number>@129.123.61.22 -p 4242
```
2. Create and activate a conda environment:
```
source /home/software/miniforge3/etc/profile.d/conda.sh
conda create --name ai-arch python=3.11
conda activate ai-arch
```

3. Install PyTorch:
```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```
(a few GB; takes several minutes)

4. Install Hunyuan3D-2:
```
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git
cd Hunyuan3D-2
pip install -r requirements.txt
pip install -e .
```

5. Download the model weights:
```
hf download tencent/Hunyuan3D-2mini --include "hunyuan3d-dit-v2-mini/*"
```

6. Pin compatible library versions (the defaults break Hunyuan3D-2):
```
pip install diffusers==0.39.0 transformers==4.57.6 huggingface_hub==0.36.2
```
(Exact working versions are in `requirements-lock.txt`.)

7. Create the project folder and copy in the prototype code.

   On the cluster:
```
mkdir -p ~/projects/image-to-3d-prototype
```

   Then, from a separate terminal on your own computer, in the folder containing `pipeline.py`:
```
scp -i <path-to-private-key> -P 4242 pipeline.py <your-a-number>@129.123.61.22:projects/image-to-3d-prototype/
```

## How to Run

1. Run the pipeline on an example image (these ship with the Hunyuan3D-2 repo):

```
conda activate ai-arch
cd ~/projects/image-to-3d-prototype
srun --nodelist=zac --gres=gpu:1 --time=00:20:00 python -u pipeline.py ~/projects/Hunyuan3D-2/assets/example_images/1738.png
```

The STL is saved in the current folder, named after the image (`1738.stl`), and a log is written to `pipeline.log`. If `zac` is busy, use `adrian`, `zengief`, or `frutiger` instead.

2. (Optional) Run on your own image. Copy it to the cluster from your own computer:

```
scp -i <path-to-private-key> -P 4242 <your-image> <your-a-number>@129.123.61.22:projects/image-to-3d-prototype/
```

Then, on the cluster:

```
cd ~/projects/image-to-3d-prototype
srun --nodelist=zac --gres=gpu:1 --time=00:20:00 python -u pipeline.py <your-image>
```

The image must be a `.png`, `.jpg`, or `.jpeg` between 256 and 4096 pixels per side. The STL is saved in the same folder, named after your image.

## Output

The output will be an STL file named after the name of the input image along with the pipeline log, which includes information about the run.

## Notes / Limitations

The image validation will only check the format of the image and not the content, so a limitation right now is that the system will process a blank image which creates a weird mesh. 