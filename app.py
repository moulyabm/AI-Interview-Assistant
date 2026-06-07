from flask import Flask, render_template, request
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = Flask(__name__)

llm = ChatOllama(
    model="phi3:mini",
    temperature=0.7
)

@app.route("/", methods=["GET", "POST"])
def index():

    questions = None

    if request.method == "POST":

        role = request.form["role"]

        prompt = ChatPromptTemplate.from_template(
            "Generate 5 interview questions for the role: {role}"
        )

        chain = prompt | llm

        response = chain.invoke({"role": role})

        questions = response.content

    return render_template(
        "index.html",
        questions=questions
    )


@app.route("/evaluate", methods=["POST"])
def evaluate():

    question = request.form["question"]
    answer = request.form["answer"]

    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert interviewer.

        Question:
        {question}

        Candidate Answer:
        {answer}

        Evaluate:
        1. Score out of 10
        2. Strengths
        3. Weaknesses
        4. Suggestions for Improvement
        """
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "question": question,
            "answer": answer
        }
    )

    return render_template(
        "result.html",
        result=response.content
    )


if __name__ == "__main__":
    app.run(debug=True)