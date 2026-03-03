# Langchain Chat CSV/PDF with OpenAI
> You can find the step-by-step video tutorial to build this application [on YouTube](https://youtu.be/tjeti5vXWOU).

This is a Python application that enables you to load a CSV or PDF file and ask questions about its contents using natural language. The application leverages OpenAI models through LangChain.

## How it works

For CSV files, the app uses a LangChain CSV agent. For PDF files, the app extracts text and asks the model to answer from document content only.

The app also supports model fallback: you can provide multiple models, and if one fails, it automatically tries the next.

The application employs Streamlit to create the graphical user interface (GUI) and utilizes Langchain to interact with the LLM.

## Installation

To install the repository, follow these steps:

1. Clone this repository to your local machine.
2. Install the necessary dependencies by running the following command:

   ```
   pip install -r requirements.txt
   ```

3. Additionally, you need to obtain an OpenAI API key and add it to the `.env` file.

Example `.env`:

```
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-3.5-turbo-instruct
OPENAI_MODELS=gpt-3.5-turbo-instruct,text-davinci-003
```

## Usage

To use the application, execute the `main.py` file using the Streamlit CLI. Make sure you have Streamlit installed before running the application. Run the following command in your terminal:

```
streamlit run main.py
```

## Contributing
This repository is intended for educational purposes only and is not designed to accept external contributions. It serves as supplemental material for the YouTube tutorial, demonstrating how to build the project.

For any suggestions or improvements related to the tutorial content, please feel free to reach out through the YouTube channel's comment section.
