# AI Image Captioning System

A production-quality Streamlit web application that generates natural English captions for uploaded images using a pretrained Hugging Face BLIP vision-language model.

This project is designed for resumes, GitHub portfolios, and placement interviews. It demonstrates model integration, polished UI design, robust image validation, practical error handling, and deployment readiness.

## Features

- Upload JPG, PNG, or WEBP images
- Preview uploaded images in a polished dark interface
- Generate human-like captions with `Salesforce/blip-image-captioning-base`
- Produce multiple caption candidates when available
- Display model name, device, confidence score, inference time, image size, image format, and resolution
- Download generated caption details as a text file
- Reset the workflow instantly
- Handle invalid images, corrupted files, large files, model-loading failures, missing internet, and memory issues
- Deploy directly to Streamlit Cloud

## Screenshots

Add screenshots after running the app locally or deploying it:

- Home and upload screen
- Generated caption screen
- Mobile responsive view

## Tech Stack

- Python
- Streamlit
- PyTorch
- Hugging Face Transformers
- BLIP image captioning model
- Pillow
- TorchVision
- Requests
- NumPy

## Folder Structure

```text
Image-Captioning-AI/
|-- app.py
|-- requirements.txt
|-- runtime.txt
|-- README.md
|-- caption.py
|-- utils.py
|-- assets/
|   |-- logo.png
|   |-- hero.jpg
|-- css/
|   |-- style.css
|-- examples/
|   |-- image1.jpg
|   |-- image2.jpg
```

## Installation

```bash
git clone <your-repository-url>
cd Image-Captioning-AI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Open the local Streamlit URL in your browser, upload an image, and click `Generate Caption`.

## Model

The application uses `Salesforce/blip-image-captioning-base`, a pretrained BLIP model from Hugging Face. It does not train a model from scratch, making the project fast to run and suitable for cloud deployment.

## Deployment On Streamlit Cloud

1. Push this project to GitHub.
2. Open Streamlit Cloud.
3. Create a new app from your repository.
4. Set the main file path to `app.py`.
5. Deploy.

Streamlit Cloud will install dependencies from `requirements.txt` and use the Python version defined in `runtime.txt`.

## Future Improvements

- Add caption tone controls such as concise, descriptive, and social media style
- Add multilingual caption translation
- Add object detection overlays
- Add batch image captioning
- Add caption history with export options
- Add image-to-alt-text accessibility mode

## License

This project is released under the MIT License.
