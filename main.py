from dotenv import load_dotenv
import os
from io import StringIO, BytesIO
from typing import List
import pandas as pd
import streamlit as st
from google import genai


def format_api_error(error: Exception) -> str:
    error_text = str(error).lower()
    if "quota" in error_text or "billing" in error_text or "resource_exhausted" in error_text:
        return "Gemini quota exceeded. Check your Google AI/GCP billing and limits."
    if "api key" in error_text or "permission" in error_text or "unauthorized" in error_text:
        return "Gemini API key is invalid or does not have access to this model."
    if "timeout" in error_text or "timed out" in error_text:
        return "Request timed out. Please try again."
    return str(error)


def get_env_config() -> tuple[str, str]:
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    return gemini_api_key, gemini_model


def parse_csv_file(csv_file) -> pd.DataFrame:
    try:
        raw_text = csv_file.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError:
        raw_text = csv_file.getvalue().decode("latin-1")

    return pd.read_csv(
        StringIO(raw_text),
        sep=None,
        engine="python",
        on_bad_lines="skip",
    )


def parse_pdf_text(pdf_file) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise ImportError("Missing optional dependency 'pypdf'. Install with: pip install pypdf") from error

    reader = PdfReader(BytesIO(pdf_file.getvalue()))
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")

    full_text = "\n".join(text_parts).strip()
    if not full_text:
        raise ValueError("Could not extract readable text from PDF.")
    return full_text


def build_csv_personalized_insights(dataframe: pd.DataFrame) -> List[str]:
    rows, cols = dataframe.shape
    numeric_columns = dataframe.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = dataframe.select_dtypes(exclude=["number"]).columns.tolist()

    insights = [
        f"Rows: {rows}",
        f"Columns: {cols}",
        f"Numeric columns: {len(numeric_columns)}",
        f"Categorical columns: {len(categorical_columns)}",
    ]

    high_value_keywords = ["sales", "revenue", "amount", "price", "profit", "cost"]
    likely_business_columns = [
        column for column in dataframe.columns if any(keyword in column.lower() for keyword in high_value_keywords)
    ]
    if likely_business_columns:
        insights.append(f"Business-focused columns detected: {', '.join(likely_business_columns[:5])}")

    return insights


def get_recommended_questions(dataframe: pd.DataFrame) -> List[str]:
    recommendations: List[str] = [
        "How many rows and columns are in this dataset?",
        "Show a quick summary of this dataset.",
    ]

    numeric_columns = dataframe.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = dataframe.select_dtypes(exclude=["number"]).columns.tolist()

    if numeric_columns:
        first_numeric = numeric_columns[0]
        recommendations.extend(
            [
                f"What is the total of {first_numeric}?",
                f"What is the average of {first_numeric}?",
                f"What are the top 5 values in {first_numeric}?",
            ]
        )

    if categorical_columns:
        first_categorical = categorical_columns[0]
        recommendations.extend(
            [
                f"What are the unique values in {first_categorical}?",
                f"What is the most frequent value in {first_categorical}?",
            ]
        )

    return recommendations[:6]


def get_pdf_recommended_questions(pdf_text: str) -> List[str]:
    preview = " ".join(pdf_text.split())[:500]
    recommendations = [
        "Summarize this document in 5 bullet points.",
        "What are the key decisions or action items in this document?",
        "What are the most important dates, names, or numbers mentioned?",
        "What risks or constraints are described in this document?",
        "Draft a concise executive summary from this document.",
    ]

    if "invoice" in preview.lower() or "bill" in preview.lower():
        recommendations.append("Extract invoice totals, due date, and line items.")
    elif "contract" in preview.lower() or "agreement" in preview.lower():
        recommendations.append("List obligations, deadlines, and termination clauses.")

    return recommendations[:6]


def query_csv_with_gemini(dataframe: pd.DataFrame, query: str, gemini_api_key: str, gemini_model: str) -> str:
    client = genai.Client(api_key=gemini_api_key)

    sample_text = dataframe.head(50).to_string(index=False)
    column_list = ", ".join([str(column) for column in dataframe.columns])
    prompt = f"""
You are a data analyst.
Use only the CSV sample below to answer the question.
If the answer is not available, say you do not know.

Columns:
{column_list}

CSV sample:
{sample_text}

Question: {query}
Answer clearly.
"""

    response = client.models.generate_content(
        model=gemini_model,
        contents=prompt,
    )
    return response.text if hasattr(response, "text") else str(response)


def query_pdf_with_gemini(pdf_text: str, query: str, gemini_api_key: str, gemini_model: str) -> str:
    client = genai.Client(api_key=gemini_api_key)
    prompt = f"""
You are a document analyst.
Use only the document text below to answer the question.
If the answer is not available in the text, say you do not know.

Document text:
{pdf_text[:12000]}

Question: {query}
Answer clearly.
"""

    response = client.models.generate_content(
        model=gemini_model,
        contents=prompt,
    )
    return response.text if hasattr(response, "text") else str(response)


def main():
    load_dotenv()
    st.set_page_config(page_title="Ask your CSV")

    gemini_api_key, gemini_model = get_env_config()

    st.header("Ask your Files 📄📈")
    st.caption(f"Model from environment: {gemini_model}")

    if not gemini_api_key:
        st.error("GEMINI_API_KEY is missing in .env")
        st.info("Add GEMINI_API_KEY and GEMINI_MODEL in .env, then rerun app.")
        return

    file_mode = st.radio("Choose source", ["CSV", "PDF"], horizontal=True)

    if file_mode == "CSV":
        uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    else:
        uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

    dataframe = None
    pdf_text = None
    if uploaded_file is not None:
        try:
            if file_mode == "CSV":
                dataframe = parse_csv_file(uploaded_file)

                st.subheader("Personalized dataset insights")
                for insight in build_csv_personalized_insights(dataframe):
                    st.write(f"- {insight}")

                st.subheader("Recommended questions")
                for idx, question in enumerate(get_recommended_questions(dataframe)):
                    if st.button(question, key=f"recommended_csv_{idx}"):
                        st.session_state["user_question"] = question
            else:
                pdf_text = parse_pdf_text(uploaded_file)
                st.subheader("Personalized document insights")
                st.write(f"- Characters extracted: {len(pdf_text)}")
                st.write(f"- Approximate words: {len(pdf_text.split())}")
                st.write(f"- Preview: {pdf_text[:180].replace(chr(10), ' ')}...")

                st.subheader("Recommended questions")
                for idx, question in enumerate(get_pdf_recommended_questions(pdf_text)):
                    if st.button(question, key=f"recommended_pdf_{idx}"):
                        st.session_state["user_question"] = question
        except Exception as error:
            st.error(f"Could not process file: {error}")
            return

    user_question = st.text_input("Ask a question", key="user_question")
    submit_clicked = st.button("Submit", type="primary", disabled=uploaded_file is None)

    if uploaded_file is None:
        st.info("Upload a CSV file to enable Submit.")
        return

    if not submit_clicked:
        return

    if not user_question or not user_question.strip():
        st.warning("Please enter a question.")
        return

    if not gemini_api_key:
        st.error("Cannot submit query because GEMINI_API_KEY is missing.")
        return

    with st.spinner(text="Analyzing via Gemini..."):
        try:
            if file_mode == "CSV":
                response = query_csv_with_gemini(
                    dataframe,
                    user_question.strip(),
                    gemini_api_key,
                    gemini_model,
                )
            else:
                response = query_pdf_with_gemini(
                    pdf_text,
                    user_question.strip(),
                    gemini_api_key,
                    gemini_model,
                )
        except Exception as error:
            st.error(f"API request failed: {format_api_error(error)}")
            return

    st.subheader("Result")
    st.write(response)


if __name__ == "__main__":
    main()
