## 📦 Dataset Setup

This project uses an external dataset (not included in the repository).

## 1. Set up your environment

If you are using conda/minconda for virtual enviroments/package manager:

`conda env create -f environment.yml`

`conda activate pixel-art-diffusion`

If you use python to create your virtual environments:

(Create wherever you hold your virtual environments)

`python3 -m venv pixel-art-diffusion`

`source pixel-art-diffusion/bin/activate`

`pip install -r requirements.txt`

### 2. Download the dataset
Source the set up bash script using:

`bash setup.sh`

This will download the dataset from kaggle and put it in a data directory.

Create the .env file needed for the python scripts.

### 3. Configure paths
Should you decide to create your own .env file and change the python scripts:

Update the `.env` file with your dataset paths.
- Use Unix-style paths (`/`), not Windows-style (`\`)
- Paths should be absolute (e.g., `/home/user/...`)
- Do not wrap paths in quotes

### 4. Notes
- Dataset files are ignored via `.gitignore`
- You are free to organize data locally as needed