# GenST

## Setup Instructions

1. **Install Environment**
    - Set up the required environment using your preferred package manager (e.g., `conda`, `pip`). Refer to `requirements.txt` if available.

2. **Configure Hugging Face Token**
    - Create a `.env` file in the project root.
    - Add your Hugging Face token:
      ```
      HF_TOKEN=your_huggingface_token_here
      ```

3. **Download Datasets**
    - Run the dataset download script:
      ```bash
      python DOWNLOAD.py
      ```

4. **Preprocessing and Training**
    - Open `WORKFLOW_preprocessing.ipynb` for step-by-step preprocessing and example training workflow.
