## 📦 Dataset Setup

This project uses an external dataset (not included in the repository).

### 1. Download the dataset
Download the dataset from Kaggle (or your source of choice) and place it locally.

### 2. Configure paths
Update the `.env` file with your dataset paths.

- Use Unix-style paths (`/`), not Windows-style (`\`)
- Paths should be absolute (e.g., `/home/user/...`)
- Do not wrap paths in quotes

### 3. Data loading workflow
- If using the Kaggle API, enable the download code in the data exploration script
- After downloading, disable the Kaggle code and use local file paths

### 4. Notes
- Dataset files are ignored via `.gitignore`
- You are free to organize data locally as needed