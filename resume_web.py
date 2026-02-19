import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Web Page Configuration
st.set_page_config(page_title="AI Resume Matcher", page_icon="📄")

st.title("📄 AI Resume-to-Job Matcher")
st.write("Upload your resume and paste the job description to see how well you match!")

# --- 1. Function to Extract Text from PDF ---
def extract_text_from_pdf(file):
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + " "
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""

# --- 2. Function to Calculate Similarity ---
def calculate_match(resume_text, job_desc):
    # TF-IDF converts text into a mathematical matrix
    content = [resume_text, job_desc]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(content)
    
    # Cosine Similarity calculates the angle between the two text vectors
    similarity_matrix = cosine_similarity(matrix)
    return similarity_matrix[0][1] * 100

# --- 3. The Web Interface ---

# This creates the "Add/Load" button that opens your computer's files
uploaded_file = st.file_uploader("Step 1: Upload your Resume (PDF format)", type=["pdf"])

# Area to paste the job description
job_description = st.text_area("Step 2: Paste the Job Description here", height=200)

if st.button("Step 3: Calculate Match Score"):
    if uploaded_file is not None and job_description.strip() != "":
        with st.spinner('AI is analyzing your resume...'):
            # Get text from the uploaded PDF
            resume_text = extract_text_from_pdf(uploaded_file)
            
            if resume_text.strip() == "":
                st.warning("Could not extract text. Please ensure the PDF is not an image.")
            else:
                # Calculate the score
                score = calculate_match(resume_text, job_description)
                
                # Display Results
                st.subheader(f"Match Score: {score:.2f}%")
                
                # Visual feedback based on score
                if score >= 70:
                    st.success("✅ This is a strong match!")
                    st.balloons()
                elif score >= 40:
                    st.info("🟡 You have some matching skills, but consider adding more keywords.")
                else:
                    st.error("🔴 Low match. Try tailoring your resume to the job description.")
    else:
        st.warning("Please upload a resume and provide a job description.")