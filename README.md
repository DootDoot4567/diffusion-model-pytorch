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
Download the dataset from Kaggle (or your source of choice) and place it locally.

### 3. Configure paths
Update the `.env` file with your dataset paths.

- Use Unix-style paths (`/`), not Windows-style (`\`)
- Paths should be absolute (e.g., `/home/user/...`)
- Do not wrap paths in quotes

### 4. Data loading workflow
- If using the Kaggle API, enable the download code in the data exploration script
- After downloading, disable the Kaggle code and use local file paths

### 5. Notes
- Dataset files are ignored via `.gitignore`
- You are free to organize data locally as needed