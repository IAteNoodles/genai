import wikipedia, json
from pydantic import BaseModel
from typing import List
from langchain_cohere import ChatCohere

llm = ChatCohere(cohere_api_key="YOUR_API_KEY", model="command-nightly", temperature=0)

class Info(BaseModel):
    institution_name: str
    founder: str
    founded_year: str
    branches: List[str]
    employees: str
    summary: str

name = input("Institution name: ")
wiki = wikipedia.summary(name, sentences=10)

resp = llm.invoke(f"Data: {wiki}\n\nReturn JSON only for {name} matching this schema:\n{Info.schema_json()}")

r = Info(**json.loads(resp.content))

print(f"Name     : {r.institution_name}")
print(f"Founder  : {r.founder}")
print(f"Founded  : {r.founded_year}")
print(f"Employees: {r.employees}")
print(f"Branches : {', '.join(r.branches)}")
print(f"Summary  : {r.summary}")
