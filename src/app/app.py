"""
Streamlit Web Application for Handwritten Algorithm to Python Converter
Upload an image → Get Python code
"""

import streamlit as st
import sys
import os
from pathlib import Path
import tempfile

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from ocr.predict import OCRPredictor
from parser.algo_to_python import convert_algorithm_to_python, validate_python_code
from preprocessing.image_preprocess import ImagePreprocessor

# Page configuration
st.set_page_config(
    page_title="Handwritten Algorithm to Python",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .code-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
    .error-box {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ocr_model(model_path):
    """Load OCR model (cached)"""
    try:
        predictor = OCRPredictor(model_path=model_path)
        return predictor
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        return None


def main():
    """Main application"""
    
    # Header
    st.markdown('<div class="main-header">🐍 Handwritten Algorithm to Python</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Convert handwritten algorithms to executable Python code using AI</div>', unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.title("⚙️ Configuration")
    
    model_path = st.sidebar.text_input(
        "Model Path",
        value="models/best_model.pth",
        help="Path to trained OCR model"
    )
    
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Minimum confidence for predictions"
    )
    
    show_intermediate = st.sidebar.checkbox(
        "Show Intermediate Steps",
        value=True,
        help="Display OCR text and parsing steps"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info("""
    This application uses:
    - **OCR Model**: CNN-RNN-CTC architecture
    - **Parser**: Rule-based French to Python translator
    - **Training**: Kaggle GPU with 82K+ samples
    """)
    
    # Main content area
    tabs = st.tabs(["📤 Upload Image", "📝 Manual Input", "ℹ️ How It Works"])
    
    # Tab 1: Upload Image
    with tabs[0]:
        st.subheader("Upload Handwritten Algorithm Image")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['png', 'jpg', 'jpeg'],
                help="Upload a clear image of your handwritten algorithm"
            )
            
            if uploaded_file is not None:
                # Display uploaded image
                st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
                
                # Process button
                if st.button("🚀 Convert to Python", type="primary", use_container_width=True):
                    with st.spinner("Processing image..."):
                        try:
                            # Save temporary file
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                                tmp_file.write(uploaded_file.getvalue())
                                tmp_path = tmp_file.name
                            
                            # Show preprocessing steps
                            if show_intermediate:
                                with st.expander("🔍 Preprocessing Steps", expanded=False):
                                    preprocessor = ImagePreprocessor()
                                    steps = preprocessor.preprocess_with_steps(tmp_path)
                                    
                                    cols = st.columns(3)
                                    with cols[0]:
                                        st.markdown("**Grayscale**")
                                        st.image(steps['grayscale'], use_container_width=True, clamp=True)
                                    with cols[1]:
                                        st.markdown("**Threshold**")
                                        st.image(steps['threshold'], use_container_width=True, clamp=True)
                                    with cols[2]:
                                        st.markdown("**Resized**")
                                        st.image(steps['resized'], use_container_width=True, clamp=True)
                            
                            # Load model
                            if not os.path.exists(model_path):
                                st.error(f"Model not found at: {model_path}")
                                st.info("Please train the model first or update the model path in the sidebar.")
                            else:
                                # OCR prediction
                                predictor = load_ocr_model(model_path)
                                
                                if predictor:
                                    result = predictor.predict_with_visualization(tmp_path)
                                    
                                    with col2:
                                        # Display results
                                        st.subheader("Results")
                                        
                                        # OCR confidence
                                        confidence = result['average_confidence']
                                        st.metric("OCR Confidence", f"{confidence:.2%}")
                                        
                                        if confidence < confidence_threshold:
                                            st.warning(f"⚠️ Low confidence ({confidence:.2%}). Results may be inaccurate.")
                                        
                                        # Show intermediate step: OCR text
                                        if show_intermediate:
                                            with st.expander("📄 OCR Extracted Text", expanded=True):
                                                st.code(result['predicted_text'], language='text')
                                        
                                        # Convert to Python
                                        python_code = convert_algorithm_to_python(result['predicted_text'])
                                        
                                        # Validate code
                                        is_valid, validation_msg = validate_python_code(python_code)
                                        
                                        # Display Python code
                                        st.subheader("🐍 Generated Python Code")
                                        
                                        if is_valid:
                                            st.markdown('<div class="success-box">✅ Code is syntactically valid!</div>', unsafe_allow_html=True)
                                        else:
                                            st.markdown(f'<div class="error-box">❌ {validation_msg}</div>', unsafe_allow_html=True)
                                        
                                        st.code(python_code, language='python')
                                        
                                        # Download button
                                        st.download_button(
                                            label="💾 Download Python Code",
                                            data=python_code,
                                            file_name="generated_algorithm.py",
                                            mime="text/x-python"
                                        )
                                        
                                        # Character-level confidence
                                        if show_intermediate and len(result['character_confidences']) > 0:
                                            with st.expander("📊 Character-Level Confidence"):
                                                for char_info in result['character_confidences'][:10]:  # Show first 10
                                                    st.text(f"{char_info['character']}: {char_info['confidence']:.2%}")
                            
                            # Clean up temp file
                            os.unlink(tmp_path)
                            
                        except Exception as e:
                            st.error(f"Error processing image: {str(e)}")
                            st.exception(e)
        
        with col2:
            if uploaded_file is None:
                st.info("👈 Upload an image to get started!")
                st.markdown("""
                ### Tips for best results:
                - Use clear, well-lit images
                - Ensure text is readable and not blurry
                - Avoid heavy shadows or glare
                - Write clearly with good spacing
                """)
    
    # Tab 2: Manual Input
    with tabs[1]:
        st.subheader("Enter Algorithm Manually")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("**French Pseudocode:**")
            pseudocode = st.text_area(
                "Enter algorithm in French pseudocode",
                height=300,
                placeholder="""Example:
algorithme
    VAR_0 ← 12
    VAR_1 ← 19
    si ( VAR_0 > VAR_1 ) alors 
        VAR_2 ← 41
    fin si
fin""",
                label_visibility="collapsed"
            )
            
            if st.button("🔄 Convert", type="primary", use_container_width=True):
                if pseudocode.strip():
                    python_code = convert_algorithm_to_python(pseudocode)
                    is_valid, validation_msg = validate_python_code(python_code)
                    
                    with col2:
                        st.markdown("**Generated Python Code:**")
                        
                        if is_valid:
                            st.success("✅ Code is syntactically valid!")
                        else:
                            st.error(f"❌ {validation_msg}")
                        
                        st.code(python_code, language='python')
                        
                        st.download_button(
                            label="💾 Download",
                            data=python_code,
                            file_name="algorithm.py",
                            mime="text/x-python"
                        )
                else:
                    st.warning("Please enter some pseudocode first!")
        
        with col2:
            if not pseudocode or not pseudocode.strip():
                st.info("👈 Enter pseudocode to see Python output")
    
    # Tab 3: How It Works
    with tabs[2]:
        st.subheader("How It Works")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 1️⃣ Image Input")
            st.info("""
            Upload a photo or scan of your handwritten algorithm.
            The image is preprocessed using OpenCV for better recognition.
            """)
        
        with col2:
            st.markdown("### 2️⃣ OCR Recognition")
            st.info("""
            A deep learning model (CNN-RNN-CTC) recognizes the handwritten text.
            Trained on 82,000+ algorithm images.
            """)
        
        with col3:
            st.markdown("### 3️⃣ Code Generation")
            st.info("""
            French pseudocode is parsed and converted to Python.
            Syntax is validated before output.
            """)
        
        st.markdown("---")
        st.markdown("### Supported Syntax")
        
        syntax_examples = {
            "Variables": "VAR_0 ← 10 → var_0 = 10",
            "Lists": "LIST_0 ← [ 1, 2, 3 ] → list_0 = [1, 2, 3]",
            "Conditions": "si ( x > 5 ) alors ... fin si → if x > 5: ...",
            "Loops (for)": "pour i dans LIST_0 faire ... → for i in list_0: ...",
            "Loops (while)": "tant que ( x < 10 ) faire ... → while x < 10: ...",
            "Functions": "taille(LIST_0) → len(list_0)",
        }
        
        cols = st.columns(2)
        for idx, (title, example) in enumerate(syntax_examples.items()):
            with cols[idx % 2]:
                st.markdown(f"**{title}:**")
                st.code(example, language='text')


if __name__ == "__main__":
    main()
