from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
load_dotenv()

os.environ["LANGCHAIN_PROJECT"] = "Sequential Chain Example"

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model1 = ChatOpenAI(model='gpt-4o-mini', temperature=0.7)
model2 = ChatOpenAI(model='gpt-4o-mini', temperature=0.5)
parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

config = {
    "run_name": "sequential_chain_run_v1",
    "tag": "sequential_chain_example_v1, test_chain, sequential",
    "description": "A sequential chain that generates a report and then summarizes it.",
    "metadata": {
        "author": "Your Name",
        "version": "1.0",
        "purpose": "Demonstrate sequential chaining in LangChain"
    }
}

result = chain.invoke({'topic': 'Unemployment in Pakistan'}, config=config)

print(result)
