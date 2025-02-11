from fastapi import FastAPI
from ortools.init.python import init
from ortools.linear_solver import pywraplp
app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}
