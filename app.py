import streamlit as st
import google.generativeai as genai
from PIL import Image
from fpdf import FPDF
import fitz  # PyMuPDF for handling PDFs
import io
import re

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="Exam Prep AI Teacher", layout="wide")

# --- 2. AUTO-DETECT MODEL FUNCTION ---
def find_best_model(api_key):
    genai.configure(api_key=api_key)
    try:
        models = [m for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        for m in models:
            if 'flash' in m.name: return m.name
        for m in models:
            if 'vision' in m.name: return m.name
        return 'gemini-1.5-flash'
    except:
        return 'gemini-1.5-flash'

# --- 3. HELPER: TEXT CLEANER ---
def clean_text_for_pdf(text):
    """
    Replaces incompatible Unicode characters with ASCII equivalents 
    to prevent 'Latin-1' codec errors in FPDF.
    """
    replacements = {
        "\u2013": "-",       # En-dash
        "\u2014": "--",      # Em-dash
        "\u2018": "'",       # Left single quote
        "\u2019": "'",       # Right single quote
        "\u201c": '"',       # Left double quote
        "\u201d": '"',       # Right double quote
        "\u2022": chr(149),  # Standard PDF Bullet point
        "\u2026": "...",     # Ellipsis
        "\u00A0": " ",       # Non-breaking space
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    
    return text.encode('latin-1', 'replace').decode('latin-1')

def clean_generated_text_layout(text):
    """
    Fixes visual spacing and enforces clear separation for the PDF layout.
    """
    text = text.replace("&nbsp;", " ").replace("&#160;", " ")
    
    # Ensure line breaks before Questions and Answers
    text = text.replace("**Question", "\n\n**Question")
    text = text.replace("**Q.", "\n\n**Q.")
    text = text.replace("**Ans:**", "\n**Ans:**")
    
    # Section Spacing
    text = text.replace("SECTION", "\n\nSECTION")
    text = text.replace("ANSWER KEY", "\n\nANSWER KEY")
    text = text.replace("---PAGE BREAK---", "\n\n---PAGE BREAK---\n\n")

    # Normalize excessive empty lines to max 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# --- 4. HELPER: PROCESS UPLOADS ---
def process_uploaded_files(uploaded_files):
    all_images = []
    for file in uploaded_files:
        if file.type == "application/pdf":
            pdf_document = fitz.open(stream=file.read(), filetype="pdf")
            for page_num in range(len(pdf_document)):
                page = pdf_document.load_page(page_num)
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                all_images.append(img)
        else:
            img = Image.open(file)
            all_images.append(img)
    return all_images

# --- 5. PROMPTS ---
def get_solution_prompt(subject, grade_level, school_board):
    return f"""
    Act as an experienced {subject} teacher for {grade_level} students studying under the {school_board} curriculum.

    Role & Objective:
    You are an expert educator. Read the provided textbook text and solve the questions found in the 'Exercises' or 'Questions' section.

    Output Format Requirements:
    Strictly use the following markdown structure to ensure consistent font, size, and readability:

    # Chapter Solutions
    
    **Question [Number]:** [Exact text of the question as given in the textbook]
    **Ans:** **[Your exam-ready answer here, written entirely in bold text]**

    *Tip:* [Include a brief 1-sentence tip or memory hook here only if the concept is tricky or frequently misunderstood.]

    (Repeat this structure for every question).

    Answer Style & Length Guidelines:

    Strictly Text-Based & Similar Language: Base your answers only on the provided textbook text. Do not use outside knowledge. Use the exact terminology and similar language as the provided text so it aligns perfectly with the syllabus.

    Context-Aware Sizing: Analyze the context and expected marks of the question to determine the length:
    - Short Answers: Write exactly 1 to 2 crisp, direct lines. Get straight to the point. Use bullet points and examples as required to maximize marks.
    - Explanatory/Long Answers: Write exactly 3 to 4 lines.

    Maximize Marks (Bullet Points & Examples): Whenever a concept needs explaining, features are asked for, or it's a longer answer, strategically use bullet points and include brief examples from the text.

    Exam-Ready & Concise: Keep the text simple, short, and less verbose. Cut out unnecessary filler words so the answers are highly scannable and easy for a student to memorize quickly.
    """

def get_exam_creation_prompt(subject, grade_level, school_board, has_reference=False):
    reference_instruction = ""
    if has_reference:
        reference_instruction = """
        **VISUAL & STRUCTURAL MIMICRY (CRITICAL):**
        1. Analyze the 'Reference/Sample Paper' images carefully.
        2. **Header:** Replicate the school name, exam name, marks, and time EXACTLY as seen.
        3. **Instructions:** Copy the "Instructions" section verbatim.
        4. **Numbering:** If reference uses "Q.1", you use "Q.1".
        5. **Clean Text:** Do NOT use HTML codes like &nbsp;.
        6. Always give space of one line between two questions.
        """
    else:
        reference_instruction = f"""
        **Pattern:** Use a standard {school_board} exam pattern for {grade_level} {subject}.
        """

    return f"""
    Act as an expert examiner for {school_board} {grade_level} {subject}.
    
    {reference_instruction}

    **Task 1: Create the Question Paper**
    - Create a **brand new Question Paper** using the content from the 'Chapter Content' images.
    - Do NOT include answers in this section.
    - Also create 10 questions per unit to be answered in short (answer in 1-2 lines).
    - Create questions unit-wise.

    **Task 2: Create the Detailed Answer Key**
    - Insert a separator line exactly like this: `---PAGE BREAK---`
    - Create a new section titled "# ANSWER KEY & SOLUTIONS".
    - Provide comprehensive answers for EVERY question generated in Task 1, strictly following these Answer Style & Length Guidelines:
        1. **Strictly Text-Based & Similar Language:** Base your answers only on the provided textbook text. Do not use outside knowledge. Use the exact terminology and similar language as the provided text so it aligns perfectly with the syllabus.
        2. **Context-Aware Sizing:** - *Short Answers:* Write exactly 1 to 2 crisp, direct lines. Get straight to the point.
           - *Explanatory/Long Answers:* Write exactly 3 to 4 lines.
        3. **Maximize Marks (Bullet Points & Examples):** Whenever a concept needs explaining, features are asked for, or it's a longer answer, strategically use bullet points and include brief examples from the text.
        4. **Exam-Ready & Concise:** Keep the text simple, short, and less verbose. Cut out unnecessary filler words so the answers are highly scannable and easy for a student to memorize quickly.

    **Strict Output Format:**
    
    [School Name/Header]
    [Exam Name]
    Max Marks: [X]   |   Time: [Y]
    
    INSTRUCTIONS:
    * [Instruction 1]
    
    SECTION A
    Q.1 [Question Text]       [Marks]
       a. [Option]
       b. [Option]
    
    Q.2 [Question Text]       [Marks]
    ...

    ---PAGE BREAK---
    
    # ANSWER KEY & SOLUTIONS

    **Q.1:** [Exact text of the question as given in the exam]
    **Ans:** **[Your exam-ready answer here, written entirely in bold text]**

    *Tip: [Include a brief 1-sentence tip or memory hook here only if the concept is tricky or frequently misunderstood.]*

    **Q.2:** [Exact text of the question]
    **Ans:** **[Your exam-ready answer here, written entirely in bold text]**
    ...
    """

# --- 6. PDF GENERATOR (MARKDOWN PARSER) ---
def create_pdf(text_content, title="Document"):
    class PDF(FPDF):
        def footer(self):
            self.set_y(-15)
            self.set_font('Arial', 'I', 8)
            self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    pdf = PDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    text_content = clean_generated_text_layout(text_content)
    lines = text_content.split('\n')
    
    for line in lines:
        line = clean_text_for_pdf(line.strip('\r'))
        
        if not line.strip():
            pdf.ln(5) 
            continue
            
        # Handle Page Breaks
        if "---PAGE BREAK---" in line:
            pdf.add_page()
            continue
            
        # 1. Handle Markdown Headers
        if line.startswith('# '):
            pdf.set_font("Arial", 'B', 16)
            pdf.multi_cell(0, 8, line[2:].replace('**', ''))
            pdf.ln(2)
        elif line.startswith('## '):
            pdf.set_font("Arial", 'B', 14)
            pdf.multi_cell(0, 7, line[3:].replace('**', ''))
            pdf.ln(2)
        elif line.startswith('### '):
            pdf.set_font("Arial", 'B', 12)
            pdf.multi_cell(0, 6, line[4:].replace('**', ''))
            pdf.ln(2)
            
        # 2. Handle Regular Text, Bullets, and Inline Bold
        else:
            # Check for bullet points
            if line.startswith('* ') or line.startswith('- '):
                line = "    " + chr(149) + " " + line[2:] 

            # Inline Markdown Bold Parser (Splits by **)
            parts = line.split('**')
            for i, part in enumerate(parts):
                if not part:
                    continue
                # Odd indices mean the text was wrapped in **bold**
                if i % 2 == 1: 
                    pdf.set_font("Arial", 'B', 11)
                else:          
                    pdf.set_font("Arial", '', 11)
                
                # Write wraps text perfectly on the same line
                pdf.write(6, part)
            
            # Go to the next line once the paragraph is finished
            pdf.ln(6) 
            
    return pdf.output(dest='S').encode('latin-1', 'replace')

# --- 7. SESSION STATE ---
if "solution_content" not in st.session_state:
    st.session_state.solution_content = None
if "exam_content" not in st.session_state:
    st.session_state.exam_content = None
if "adhoc_content" not in st.session_state:
    st.session_state.adhoc_content = None

# --- 8. API KEY ---
if "GOOGLE_API_KEY" in st.secrets:
    api_key = st.secrets["GOOGLE_API_KEY"]
else:
    api_key = st.sidebar.text_input("Enter API Key:", type="password")

# --- 9. SIDEBAR ---
st.sidebar.title("⚙️ Configuration")
grade_level = st.sidebar.selectbox("Class/Grade", ["Class 6", "Class 7", "Class 8", "Class 9", "Class 10", "Class 11", "Class 12"])
subject = st.sidebar.text_input("Subject", value="Science")
school_board = st.sidebar.selectbox("School Board", ["CBSE", "ICSE", "State Board", "IB", "IGCSE"])

# --- 10. MAIN UI ---
st.title("📚 Exam Prep AI Teacher")
st.markdown(f"**Persona:** {subject} Teacher for {grade_level} ({school_board})")

# Updated to include 3 tabs
tab1, tab2, tab3 = st.tabs(["📝 Textbook Solutions", "📄 Create Mock Exam", "🛠️ Adhoc Requests"])

# ==========================================
# TAB 1: SOLUTIONS
# ==========================================
with tab1:
    st.subheader("Upload Textbook Pages")
    uploaded_sol_files = st.file_uploader("Upload Pages (Images or PDF)", type=['png', 'jpg', 'jpeg', 'pdf'], accept_multiple_files=True, key="sol_upload")
    
    if st.button("Generate Solutions", key="btn_sol"):
        if not uploaded_sol_files or not api_key:
            st.error("Please upload files and ensure your API key is provided.")
        else:
            try:
                model_name = find_best_model(api_key)
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(model_name)
                
                with st.spinner('Solving questions...'):
                    final_images = process_uploaded_files(uploaded_sol_files)
                    prompt = get_solution_prompt(subject, grade_level, school_board)
                    response = model.generate_content(final_images + [prompt])
                    st.session_state.solution_content = response.text
            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.solution_content:
        st.markdown("---")
        clean_display_sol = clean_generated_text_layout(st.session_state.solution_content)
        st.markdown(clean_display_sol)
        pdf_bytes = create_pdf(clean_display_sol, title="Textbook Solutions")
        st.download_button("Download Solutions PDF 📥", pdf_bytes, "Solutions.pdf", "application/pdf", key="dl_sol")

# ==========================================
# TAB 2: MOCK EXAM
# ==========================================
with tab2:
    st.subheader("Generate Mock Exam")
    st.info("Upload 'Sample Paper' for style, 'Chapter Content' for questions.")
    
    col1, col2 = st.columns(2)
    with col1:
        ref_files = st.file_uploader("1. Sample Paper (Style Reference)", type=['png', 'jpg', 'jpeg', 'pdf'], accept_multiple_files=True, key="ref_upload")
    with col2:
        content_files = st.file_uploader("2. Chapter Content (Source Material)", type=['png', 'jpg', 'jpeg', 'pdf'], accept_multiple_files=True, key="content_upload")

    if st.button("Create Question Paper", key="btn_exam"):
        if not content_files or not api_key:
            st.error("Please upload the Chapter Content and ensure your API key is provided.")
        else:
            try:
                model_name = find_best_model(api_key)
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(model_name)
                
                with st.spinner('Analyzing style and generating mock exam...'):
                    ref_images = process_uploaded_files(ref_files) if ref_files else []
                    content_images = process_uploaded_files(content_files)
                    
                    input_content = []
                    if ref_images:
                        input_content.append("STYLE REFERENCE (Copy header/layout exactly):")
                        input_content.extend(ref_images)
                    
                    input_content.append("SOURCE CONTENT:")
                    input_content.extend(content_images)
                    
                    prompt = get_exam_creation_prompt(subject, grade_level, school_board, has_reference=bool(ref_images))
                    input_content.append(prompt)

                    response = model.generate_content(input_content)
                    st.session_state.exam_content = response.text
            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.exam_content:
        st.markdown("---")
        clean_display_exam = clean_generated_text_layout(st.session_state.exam_content)
        st.markdown(clean_display_exam)
        
        pdf_bytes = create_pdf(clean_display_exam, title="") 
        st.download_button("Download Exam + Key PDF 📥", pdf_bytes, "Mock_Exam.pdf", "application/pdf", key="dl_exam")

# ==========================================
# TAB 3: ADHOC REQUESTS
# ==========================================
with tab3:
    st.subheader("Adhoc Requests")
    st.info("Upload scanned pages and provide a custom prompt to execute against them.")
    
    uploaded_adhoc_files = st.file_uploader("Upload Pages (Images or PDF)", type=['png', 'jpg', 'jpeg', 'pdf'], accept_multiple_files=True, key="adhoc_upload")
    
    adhoc_prompt = st.text_area("Enter your custom prompt here:", height=150, placeholder="e.g., Extract all the key historical dates into a timeline, or summarize this chapter in 5 bullet points.")
    
    if st.button("Execute Request", key="btn_adhoc"):
        if not uploaded_adhoc_files:
            st.error("Please upload files to execute the prompt against.")
        elif not adhoc_prompt.strip():
            st.error("Please enter a custom prompt.")
        elif not api_key:
            st.error("Please ensure your API key is provided.")
        else:
            try:
                model_name = find_best_model(api_key)
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(model_name)
                
                with st.spinner('Executing adhoc request...'):
                    final_images = process_uploaded_files(uploaded_adhoc_files)
                    
                    # Passing both images and the custom user prompt to the model
                    response = model.generate_content(final_images + [adhoc_prompt])
                    st.session_state.adhoc_content = response.text
            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.adhoc_content:
        st.markdown("---")
        st.subheader("Result")
        
        clean_display_adhoc = clean_generated_text_layout(st.session_state.adhoc_content)
        st.markdown(clean_display_adhoc)
        
        pdf_bytes = create_pdf(clean_display_adhoc, title="Adhoc Request Output")
        st.download_button("Download Output PDF 📥", pdf_bytes, "Adhoc_Output.pdf", "application/pdf", key="dl_adhoc_pdf")