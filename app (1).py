
import os
import re
import json
import streamlit as st

from groq import Groq
from pypdf import PdfReader
from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_CENTER


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Multilingual Study Generator",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# GROQ CONFIGURATION
# ==========================================

@st.cache_resource
def get_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return None

    return Groq(api_key=api_key)


client = get_client()

MODEL = "openai/gpt-oss-20b"


# ==========================================
# LANGUAGE OPTIONS
# ==========================================

languages = [
    "English",
    "Tamil",
    "Hindi",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Bengali",
    "Marathi"
]


# ==========================================
# SESSION STATE
# ==========================================

if "result" not in st.session_state:
    st.session_state.result = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = []

if "quiz_submitted" not in st.session_state:
    st.session_state.quiz_submitted = False


# ==========================================
# AI GENERATION FUNCTION
# ==========================================

def generate_ai_content(prompt):

    if client is None:
        return "ERROR: Groq API key is missing."

    try:

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an intelligent educational assistant. "
                        "Generate accurate, clear, well-organised and "
                        "student-friendly educational content. "
                        "Follow the requested language and format."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.5
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"ERROR: {str(e)}"


# ==========================================
# PDF TEXT EXTRACTION
# ==========================================

def extract_pdf_text(pdf_file):

    try:

        reader = PdfReader(pdf_file)

        extracted_text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                extracted_text += page_text + "\n"

        if not extracted_text.strip():
            return None

        return extracted_text[:20000]

    except Exception as e:

        st.error(f"PDF extraction error: {e}")

        return None


# ==========================================
# CONTENT PROMPTS
# ==========================================

def create_prompt(content, task, language, difficulty):

    instructions = {

        "Simple Explanation": """
        Explain the topic in simple student-friendly language.
        Include introduction, definition, concepts, examples
        and conclusion.
        """,

        "Structured Notes": """
        Generate organised study notes with headings,
        subheadings, definitions, important points and examples.
        """,

        "Short Summary": """
        Generate a concise summary containing all important
        concepts and key points.
        """,

        "MCQ Generation": """
        Generate exactly 10 multiple-choice questions.
        Give four options, the correct answer and a brief
        explanation for each question.
        """,

        "Important Exam Questions": """
        Generate 5 short-answer questions,
        5 long-answer questions and 3 conceptual questions.
        Organise them under separate headings.
        """,

        "Flashcard Generator": """
        Generate 10 educational flashcards.
        Each flashcard must contain a question on one side
        and a clear answer on the other side.
        Number all flashcards.
        """,

        "Key Concepts Extractor": """
        Identify the 15 most important concepts from the
        given content. Explain each concept briefly.
        Include important definitions and keywords.
        """,

        "Study Plan Generator": """
        Create a practical study plan for this topic.
        Divide the topic into learning sessions.
        Include revision, practice questions and a final review.
        """
    }

    return f"""
    You are an educational AI assistant.

    TOPIC OR CONTENT:
    {content}

    TASK:
    {instructions[task]}

    OUTPUT LANGUAGE:
    {language}

    DIFFICULTY LEVEL:
    {difficulty}

    Generate accurate, structured and useful educational content.
    Use clear headings and examples wherever appropriate.
    """


# ==========================================
# QUIZ GENERATION
# ==========================================

def generate_quiz(content, language, difficulty):

    prompt = f"""
    Generate exactly 5 multiple-choice quiz questions
    based on the following academic content.

    Language: {language}
    Difficulty: {difficulty}

    Return ONLY valid JSON in this exact structure:

    {{
      "questions": [
        {{
          "question": "Question text",
          "options": [
            "Option A",
            "Option B",
            "Option C",
            "Option D"
          ],
          "answer": "Option A",
          "explanation": "Brief explanation"
        }}
      ]
    }}

    Rules:
    - Exactly 5 questions.
    - Exactly 4 options per question.
    - The answer must exactly match one option.
    - Do not include markdown code fences.

    CONTENT:
    {content}
    """

    result = generate_ai_content(prompt)

    if result.startswith("ERROR:"):
        st.error(result)
        return []

    try:

        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            result.strip(),
            flags=re.IGNORECASE
        )

        data = json.loads(cleaned)

        questions = data["questions"]

        if not isinstance(questions, list) or len(questions) != 5:
            raise ValueError("Expected exactly five questions.")

        for q in questions:

            if (
                not isinstance(q.get("question"), str)
                or len(q.get("options", [])) != 4
                or q.get("answer") not in q.get("options", [])
            ):
                raise ValueError("Invalid quiz question format.")

        return questions

    except Exception:

        st.error(
            "The AI returned an invalid quiz format. "
            "Please generate the quiz again."
        )

        return []


# ==========================================
# PDF DOWNLOAD
# ==========================================

def create_pdf(text):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = styles["Title"]
    body_style = styles["BodyText"]

    story = []

    story.append(
        Paragraph(
            "AI-Generated Study Material",
            title_style
        )
    )

    story.append(Spacer(1, 20))

    font_path = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    )

    if os.path.exists(font_path):

        pdfmetrics.registerFont(
            TTFont("DejaVu", font_path)
        )

        body_style.fontName = "DejaVu"

    for line in text.split("\n"):

        safe_line = (
            line.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
        )

        story.append(
            Paragraph(
                safe_line if safe_line.strip() else "&nbsp;",
                body_style
            )
        )

        story.append(Spacer(1, 6))

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title(
    "📚 AI-Powered Multilingual Study Material Generator"
)

st.markdown("""
### Your Personal AI Learning Assistant

Generate notes, explanations, summaries, questions,
flashcards and quizzes using Large Language Models.
""")

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📖 Project Information")

st.sidebar.info("""
**AI-Powered Multilingual Study Material Generator**

AI Model:
GPT-OSS-20B

API:
Groq

Technologies:
- Python
- Streamlit
- PyPDF
- Prompt Engineering
""")

st.sidebar.success("8 Languages Supported")

st.sidebar.markdown("---")

st.sidebar.markdown("### Available Features")

st.sidebar.write("""
1. Simple Explanation
2. Structured Notes
3. Short Summary
4. MCQ Generation
5. Exam Questions
6. Flashcards
7. Interactive Quiz
8. AI Learning Assistant
9. Key Concepts
10. Study Planner
""")


# ==========================================
# MAIN INPUT
# ==========================================

st.header("1. Provide Study Material")

input_method = st.radio(
    "Choose input method:",
    ["Enter Topic", "Upload PDF"],
    horizontal=True
)

content = ""

if input_method == "Enter Topic":

    content = st.text_area(
        "Enter your academic topic or content:",
        placeholder="Example: Machine Learning, Deep Learning, Data Science",
        height=130
    )

    content = content.strip()

else:

    uploaded_file = st.file_uploader(
        "Upload your academic PDF",
        type=["pdf"]
    )

    if uploaded_file:

        content = extract_pdf_text(uploaded_file) or ""

        if content:

            st.success("PDF text extracted successfully!")

            with st.expander("Preview extracted content"):

                st.write(content[:3000])


st.divider()


# ==========================================
# LANGUAGE AND DIFFICULTY
# ==========================================

st.header("2. Customise Your Learning")

col1, col2 = st.columns(2)

with col1:

    language = st.selectbox(
        "Select output language:",
        languages
    )

with col2:

    difficulty = st.selectbox(
        "Select difficulty level:",
        [
            "Beginner",
            "Intermediate",
            "Advanced"
        ]
    )


st.divider()


# ==========================================
# FEATURE SELECTION
# ==========================================

st.header("3. Select a Learning Feature")

task = st.selectbox(
    "Choose the required feature:",
    [
        "Simple Explanation",
        "Structured Notes",
        "Short Summary",
        "MCQ Generation",
        "Important Exam Questions",
        "Flashcard Generator",
        "Interactive Quiz",
        "Key Concepts Extractor",
        "Study Plan Generator",
        "AI Learning Assistant"
    ]
)


# ==========================================
# CONTENT GENERATION
# ==========================================

if task != "AI Learning Assistant":

    if st.button(
        "✨ Generate Study Material",
        type="primary"
    ):

        if not content:

            st.warning(
                "Please enter a topic or upload a PDF first."
            )

        elif len(content.strip()) < 10:

            st.warning(
                "Please provide more academic content."
            )

        else:

            if task == "Interactive Quiz":

                with st.spinner("Preparing your interactive quiz..."):

                    quiz = generate_quiz(
                        content,
                        language,
                        difficulty
                    )

                if quiz:

                    st.session_state.quiz_data = quiz
                    st.session_state.quiz_submitted = False

            else:

                prompt = create_prompt(
                    content,
                    task,
                    language,
                    difficulty
                )

                with st.spinner(
                    "AI is preparing your study material..."
                ):

                    result = generate_ai_content(prompt)

                if result.startswith("ERROR:"):

                    st.error(result)

                else:

                    st.session_state.result = result


# ==========================================
# DISPLAY GENERATED CONTENT
# ==========================================

if st.session_state.result:

    st.divider()

    st.header("📖 Generated Study Material")

    st.markdown(st.session_state.result)

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "⬇️ Download as TXT",
            data=st.session_state.result,
            file_name="study_material.txt",
            mime="text/plain"
        )

    with col2:

        try:

            pdf_data = create_pdf(
                st.session_state.result
            )

            st.download_button(
                "📄 Download as PDF",
                data=pdf_data,
                file_name="study_material.pdf",
                mime="application/pdf"
            )

        except Exception as e:

            st.warning(
                f"PDF generation unavailable: {e}"
            )


# ==========================================
# INTERACTIVE QUIZ
# ==========================================

if st.session_state.quiz_data:

    st.divider()

    st.header("📝 Interactive Knowledge Quiz")

    st.write(
        "Answer all five questions and submit to calculate your score."
    )

    with st.form("quiz_form"):

        answers = []

        for index, question in enumerate(
            st.session_state.quiz_data
        ):

            st.subheader(
                f"Question {index + 1}"
            )

            st.write(question["question"])

            selected = st.radio(
                "Select your answer:",
                question["options"],
                key=f"quiz_{index}"
            )

            answers.append(selected)

        submitted = st.form_submit_button(
            "Submit Quiz"
        )

    if submitted:

        st.session_state.quiz_submitted = True

        score = 0

        for index, question in enumerate(
            st.session_state.quiz_data
        ):

            selected = answers[index]

            if selected == question["answer"]:
                score += 1

        st.success(
            f"Your Score: {score}/5 "
            f"({score * 20}%)"
        )

        for index, question in enumerate(
            st.session_state.quiz_data
        ):

            st.markdown(
                f"**Question {index + 1}:** "
                f"{question['question']}"
            )

            st.write(
                f"Correct Answer: {question['answer']}"
            )

            st.write(
                f"Explanation: {question['explanation']}"
            )

            st.markdown("---")

    if st.button("Clear Quiz"):

        st.session_state.quiz_data = []
        st.session_state.quiz_submitted = False

        st.rerun()


# ==========================================
# AI LEARNING ASSISTANT
# ==========================================

if task == "AI Learning Assistant":

    st.divider()

    st.header("🤖 AI Learning Assistant")

    st.write(
        "Ask questions about your selected topic or uploaded material."
    )

    if not content:

        st.info(
            "Enter a topic or upload a PDF to begin."
        )

    else:

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        user_question = st.chat_input(
            "Ask your academic question..."
        )

        if user_question:

            st.session_state.chat_history.append(
                {
                    "role": "user",
                    "content": user_question
                }
            )

            with st.chat_message("user"):

                st.markdown(user_question)

            chat_prompt = f"""
            You are a helpful educational AI assistant.

            Answer the student's question using the following
            academic content as context.

            Answer in {language}.
            Use {difficulty} level explanations.

            ACADEMIC CONTENT:
            {content[:15000]}

            STUDENT QUESTION:
            {user_question}

            If the answer is not available in the supplied content,
            clearly mention that and distinguish general knowledge
            from information found in the material.
            """

            with st.chat_message("assistant"):

                with st.spinner("Thinking..."):

                    answer = generate_ai_content(
                        chat_prompt
                    )

                st.markdown(answer)

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

        if st.button("Clear Chat History"):

            st.session_state.chat_history = []

            st.rerun()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
    <h4>AI-Powered Multilingual Study Material Generator</h4>
    <p>MSc Data Science | Generative AI and Large Language Models</p>
    <p>Educational Technology Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
