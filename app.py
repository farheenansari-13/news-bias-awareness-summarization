import streamlit as st
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from transformers import BartTokenizer, BartForConditionalGeneration
import torch

# Page configuration
st.set_page_config(
    page_title="News Bias Detector",
    page_icon="📰",
    layout="wide"
)

@st.cache_resource
def load_bias_model():
    """Load bias detection model (cached)"""
    tokenizer = DistilBertTokenizerFast.from_pretrained("najeebY/bias_model_1")
    model = DistilBertForSequenceClassification.from_pretrained("najeebY/bias_model_1")
    model.eval()
    return tokenizer, model

@st.cache_resource
def load_summarization_model():
    """Load summarization model (cached)"""
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
    model.eval()
    return tokenizer, model

def detect_bias(text, tokenizer, model):
    """Detect bias in text"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, 
                      padding=True, max_length=512)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    pred = torch.argmax(outputs.logits).item()
    return "biased" if pred == 1 else "unbiased"

def summarize(text, tokenizer, model):
    """Generate summary of text"""
    inputs = tokenizer([text], max_length=1024, truncation=True, 
                       return_tensors="pt")
    
    with torch.no_grad():
        summary_ids = model.generate(
            inputs['input_ids'], 
            max_length=150, 
            min_length=60,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
    
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def main():
    # Title and description
    st.title("📰 Bias-Aware News Summarization Chatbot")
    st.markdown("""
    This app analyzes news articles for potential bias and generates summaries.
    Paste a news article below to get started!
    """)
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About")
        st.info("""
        **How it works:**
        1. Paste a news article in the text area
        2. Click "Analyze" to process
        3. Get a summary and bias prediction
        
        **Models Used:**
        - Bias Detection: DistilBERT (najeebY/bias_model_1)
        - Summarization: BART-large-CNN
        """)
        
        st.header("📊 Bias Categories")
        st.markdown("""
        - **Biased**: Article may contain subjective language or opinions
        - **Unbiased**: Article appears to be objective and factual
        """)
    
    # Load models with progress indication
    with st.spinner("Loading models... (this may take a moment on first run)"):
        try:
            bias_tokenizer, bias_model = load_bias_model()
            summ_tokenizer, summ_model = load_summarization_model()
            st.success("✅ Models loaded successfully!")
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            st.stop()
    
    # Main input area
    st.header("📝 Article Input")
    user_input = st.text_area(
        "Paste a news article:",
        height=300,
        placeholder="Paste your news article here...",
        help="Enter at least 30 characters for analysis"
    )
    
    # Character count
    char_count = len(user_input)
    st.caption(f"Character count: {char_count}")
    
    # Analyze button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_button = st.button("🔍 Analyze Article", use_container_width=True, type="primary")
    
    # Process and display results
    if analyze_button:
        if char_count < 30:
            st.warning("⚠️ Please enter a longer article (at least 30 characters).")
        else:
            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Detect bias
                status_text.text("Detecting bias...")
                progress_bar.progress(33)
                bias = detect_bias(user_input, bias_tokenizer, bias_model)
                
                # Generate summary
                status_text.text("Generating summary...")
                progress_bar.progress(66)
                summary = summarize(user_input, summ_tokenizer, summ_model)
                
                # Complete
                progress_bar.progress(100)
                status_text.text("Analysis complete!")
                
                # Display results in columns
                st.divider()
                
                # Summary section
                st.subheader("✅ Summary")
                st.markdown(f"""
                <div style='background-color: #f0f2f6; padding: 20px; border-radius: 10px;'>
                {summary}
                </div>
                """, unsafe_allow_html=True)
                
                st.divider()
                
                # Bias prediction section
                st.subheader("🧪 Bias Prediction")
                
                if bias == "biased":
                    st.error(f"**This article seems: {bias.upper()}** ⚠️")
                    st.markdown("""
                    This article may contain:
                    - Subjective language
                    - Opinion-based statements
                    - Potentially one-sided perspective
                    """)
                else:
                    st.success(f"**This article seems: {bias.upper()}** ✓")
                    st.markdown("""
                    This article appears to be:
                    - Objective and factual
                    - Balanced in perspective
                    - Neutral in tone
                    """)
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
                progress_bar.empty()
                status_text.empty()
    
    # Footer
    st.divider()
    st.caption("💡 Tip: For best results, paste complete news articles rather than headlines or snippets.")

if __name__ == "__main__":
    main()