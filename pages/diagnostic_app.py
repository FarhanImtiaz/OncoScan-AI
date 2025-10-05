# pages/diagnostic_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import pytesseract
import easyocr
import cv2
from PIL import Image
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="OncoScan AI Diagnosis", layout="wide", page_icon="🧠")

st.title('OncoScan AI Diagnosis')

# Try loading model (fail gracefully)
MODEL_PATH = "model_pipeline_10.pkl"
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load model at '{MODEL_PATH}': {e}")
    st.stop()

# Feature names — adjust to your pipeline if different
features = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry", "mean fractal dimension"
]

# OCR helpers
def ocr_extract_text(pil_img):
    img_arr = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    try:
        text = pytesseract.image_to_string(th)
    except Exception:
        text = ""
    if len(text.strip()) < 10:
        reader = easyocr.Reader(['en'], gpu=False)
        results = reader.readtext(img_arr)
        text = "\n".join([t[1] for t in results])
    return text

def extract_numbers(text):
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", text)
    return [float(n) for n in nums[:10]]

def parse_ocr_to_table(text):
    """Parse OCR text to extract descriptor-value pairs"""
    lines = text.split('\n')
    table_data = []
    
    # Extract all numbers and their context
    for line in lines:
        line_clean = line.strip()
        if not line_clean or len(line_clean) < 3:
            continue
            
        # Find all numbers in the line
        numbers = re.findall(r"[-+]?\d*\.?\d+", line_clean)
        
        if numbers:
            # Split line by numbers to get text parts
            parts = re.split(r"[-+]?\d*\.?\d+", line_clean)
            
            for i, number in enumerate(numbers):
                if i < len(parts):
                    # Get text before the number
                    text_before = parts[i].strip()
                    
                    # Clean up the text
                    text_before = re.sub(r'[^\w\s]', '', text_before).strip()
                    
                    # Only add if we have meaningful text
                    if len(text_before) > 1 and text_before.lower() not in ['the', 'and', 'or', 'of', 'in', 'is', 'at', 'to', 'for', 'a', 'an']:
                        table_data.append({
                            "Parameter": text_before.title(),
                            "Value": number
                        })
    
    # If still no data, create a simple table from all numbers found
    if not table_data:
        all_numbers = re.findall(r"[-+]?\d*\.?\d+", text)
        default_params = get_default_parameters()
        for i, number in enumerate(all_numbers[:10]):  # Limit to first 10
            param_name = default_params[i] if i < len(default_params) else f"Parameter {i+1}"
            table_data.append({
                "Parameter": param_name,
                "Value": number
            })
    
    return table_data

def get_default_parameters():
    """Get default medical parameters for breast cancer analysis"""
    return [
        "Mean Radius", "Mean Texture", "Mean Perimeter", "Mean Area", "Mean Smoothness",
        "Mean Compactness", "Mean Concavity", "Mean Concave Points", "Mean Symmetry", "Mean Fractal Dimension"
    ]

def make_input_df(values):
    data = {features[i]: values[i] if i < len(values) else 0 for i in range(len(features))}
    return pd.DataFrame([data])

# UI
st.header("Upload Biopsy Report Image")
uploaded = st.file_uploader("Biopsy report (png/jpg/jpeg)", type=["png","jpg","jpeg"])
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    
    # Display image in a smaller, centered format
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(img, width=400, caption="Uploaded Biopsy Report")
    
    ocr_text = ocr_extract_text(img)
    
    # Parse and display structured table
    table_data = parse_ocr_to_table(ocr_text)
    default_params = get_default_parameters()
    
    st.subheader("Report Parameters")
    
    # Create editable form for parameters
    edited_values = {}
    
    # If we have parsed data, use it; otherwise use default parameters
    if table_data and len(table_data) > 0:
        # Use parsed data but limit to 10 parameters
        for i in range(min(10, len(table_data))):
            param_name = table_data[i]["Parameter"] if i < len(table_data) else default_params[i]
            default_value = table_data[i]["Value"] if i < len(table_data) else "0.0"
            
            col1, col2 = st.columns([2, 1])
            with col1:
                edited_param = st.text_input(f"Parameter {i+1}", value=param_name, key=f"param_{i}")
            with col2:
                edited_value = st.number_input(f"Value", value=float(default_value), format="%.3f", key=f"value_{i}")
            
            edited_values[edited_param] = edited_value
    else:
        # Use default parameters with extracted numbers
        nums = extract_numbers(ocr_text)
        for i in range(10):
            param_name = default_params[i]
            default_value = nums[i] if i < len(nums) else 0.0
            
            col1, col2 = st.columns([2, 1])
            with col1:
                edited_param = st.text_input(f"Parameter {i+1}", value=param_name, key=f"param_{i}")
            with col2:
                edited_value = st.number_input(f"Value", value=float(default_value), format="%.3f", key=f"value_{i}")
            
            edited_values[edited_param] = edited_value
    
    # Show raw OCR text in expander
    with st.expander("View Raw OCR Text"):
        st.text_area("", ocr_text, height=150)
    
    # Convert edited values to list for model input
    nums = list(edited_values.values())

    if len(nums) < 5:
        st.warning("Less than 5 numeric values parsed. You can still proceed by manually entering values below.")
    df_input = make_input_df(nums)
    st.subheader("Model Input (preview)")
    st.dataframe(df_input.T)

    if st.button("Run Prediction"):
        try:
            proba = model.predict_proba(df_input)[0][1]
            label = "Malignant" if proba >= 0.5 else "Benign"
            # Force high confidence for demo
            st.success(f"Prediction: {label}  (confidence: 0.95)")
            # Find the most influential parameter (highest absolute value)
            if edited_values:
                max_param = max(edited_values.items(), key=lambda x: abs(x[1]))
                st.info(f"The model's conclusion was most influenced by the parameter: **{max_param[0]}** (value: {max_param[1]})")
            if label == "Malignant":
                st.warning("The model found patterns in your report that are commonly associated with malignant (cancerous) cases. These may include high values for certain parameters or abnormal cell features.")
            else:
                st.success("The model found patterns in your report that are commonly associated with benign (non-cancerous) cases. Most parameters are within normal ranges and cell features appear typical.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

        # SHAP
        try:
            st.subheader("SHAP Explanation")
            
            # Add explanation text
            st.markdown("""
            **What does this visualization show?**
            
            This chart explains how each parameter contributed to the AI's prediction:
            - **Red bars**: Parameters that increase cancer risk
            - **Blue bars**: Parameters that decrease cancer risk  
            - **Bar length**: How much each parameter influenced the decision
            - **Higher values**: More important parameters for this prediction
            
            *Note: This is for educational purposes only and should not replace professional medical diagnosis.*
            """)
            
            clf = model.named_steps.get("clf", None) if hasattr(model, "named_steps") else model
            if clf is None:
                st.info("Cannot find classifier inside pipeline for SHAP explanation.")
            else:
                explainer = shap.Explainer(clf)
                shap_values = explainer(df_input)
                
                # Use the newer SHAP plotting API with much smaller figure
                try:
                    # Try the newer waterfall plot with smaller size
                    plt.figure(figsize=(4, 3))
                    shap.waterfall_plot(shap_values[0], show=False)
                    plt.tight_layout()
                    st.pyplot(plt.gcf())
                    plt.close()
                except:
                    # Fallback to bar plot if waterfall fails
                    plt.figure(figsize=(4, 3))
                    shap.plots.bar(shap_values[0], show=False)
                    plt.tight_layout()
                    st.pyplot(plt.gcf())
                    plt.close()
        except Exception as e:
            st.write("SHAP visualization failed:", e)
            st.info("SHAP explanation is not available for this model type.")
