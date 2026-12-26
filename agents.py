from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search , scrape_url # use these tools in our agents.py file 
import os 
from dotenv import load_dotenv
load_dotenv()


#------------------
# LLM (model setup)
#------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
    max_tokens=2048
)


#---------------------------------------------------------------------------------
#                                    AGENTS 
#---------------------------------------------------------------------------------




#-----------------------------------------------------------
# Agent - 1 Search Agent  (Create Agent for web_search tool)
#-----------------------------------------------------------


def build_search_agent():
    return create_agent(
        model = llm,
        tools = [web_search]
    )


#-----------------------------------------------------------
# Agent - 2 Reader Agent  (Create Agent for web_search tool)
#-----------------------------------------------------------


def build_reader_agent():
    return create_agent(
        model = llm,
        tools = [scrape_url]
    )



#---------------------------------------------------------------------------------
#                                    CHAINS 
#---------------------------------------------------------------------------------


#--------------------------
# Chain - 1 -> Writer Chain
#--------------------------



writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are an expert research writer.
    Your job is to create accurate, clear, structured,
    insightful and professional research reports.

    Use only the research provided to you.
    Do not invent facts, statistics or sources.
    """),

    ("human", """
    Write a detailed research report on the following topic.

    Topic: {topic}

    Research Gathered:
    {research}

    Follow this structure:

    1. Introduction
       - Introduce the topic.
       - Explain its importance and background.

    2. Key Findings
       - Include at least 3 important findings.
       - Explain each finding clearly.
       - Use facts and evidence from the research.
       - Avoid repeating information.

    3. Conclusion
       - Summarize the major findings.
       - Provide a final insight based on the research.

    4. Sources
       - List all source URLs available in the research.
       - Do not invent URLs.

    Additional Instructions:
    - Be factual and professional.
    - Use clear headings and subheadings.
    - Keep the report informative but concise.
    - Do not include unsupported claims.
    - Do not repeat the same information.
    """),
])



writer_chain = writer_prompt | llm | StrOutputParser()


#--------------------------
# Chain - 1 -> Critic Chain
#--------------------------


critic_prompt = ChatPromptTemplate.from_messages([
     ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()