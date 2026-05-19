
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.llms import HuggingFacePipeline


model_name = "facebook/bart-large-cnn"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

summarizer_pipeline = pipeline(
    "text2text-generation",   
    model=model,
    tokenizer=tokenizer,
    device=-1,                
    max_new_tokens=200,
    do_sample=False
)

llm = HuggingFacePipeline(pipeline=summarizer_pipeline)


loader = TextLoader(r"C:\Users\HP\Downloads\Artificial Intelligence (AI) is tra.txt")
docs = loader.load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

split_docs = text_splitter.split_documents(docs)
print(f"Document split into {len(split_docs)} chunks.\n")


map_prompt = PromptTemplate.from_template(
    "Summarize the following text concisely:\n\n{text}"
)

map_chain = map_prompt | llm | StrOutputParser()

mapped_summaries = []

for i, doc in enumerate(split_docs):
    print(f"Summarizing chunk {i+1}/{len(split_docs)}...")
    summary = map_chain.invoke({"text": doc.page_content})
    mapped_summaries.append(summary)


combined_text = "\n".join(mapped_summaries)

reduce_prompt = PromptTemplate.from_template(
    "Combine the following summaries into one clear and concise final summary:\n\n{text}"
)

reduce_chain = reduce_prompt | llm | StrOutputParser()

final_summary = reduce_chain.invoke({"text": combined_text})


print("\n==============================")
print("FINAL CONSOLIDATED SUMMARY")
print("==============================\n")
print(final_summary)