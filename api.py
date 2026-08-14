from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Import the graph and response model from Task 4
from structured_output import graph 


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title="Support Assistant API",
    description="FastAPI wrapper around the LangGraph support assistant",
    version="1.0.0"
)


# ---------------------------------------------------------
# Request model
# ---------------------------------------------------------

class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    
class AskResponse(BaseModel):
    answer: str
    sources: list
    confidence: float

# ---------------------------------------------------------
# POST /ask
# ---------------------------------------------------------

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):

    try:
        # Send the user's query into the LangGraph
        result = graph.invoke({
            "query": request.query
        })

        # Validate the final response using the Pydantic model
        response = AskResponse.model_validate(result)

        return response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ---------------------------------------------------------
# Health check
# ---------------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Support Assistant API is running"
    }