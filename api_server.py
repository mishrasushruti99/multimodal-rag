"""
FastAPI server for Multimodal RAG System
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import shutil
from pathlib import Path
import uvicorn

import config
from rag_system import MultimodalRAG

# Initialize FastAPI app
app = FastAPI(
    title="Multimodal RAG System",
    description="API for multimodal document indexing and retrieval",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG system
rag = None


# Pydantic models
class SearchRequest(BaseModel):
    query: str
    search_type: str = "text"  # "text", "image", or "multimodal"
    top_k: int = 5
    filter_source: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    results: List[dict]
    total_results: int


class IndexResponse(BaseModel):
    success: bool
    message: str
    chunks_indexed: int
    document_type: Optional[str] = None


class StatsResponse(BaseModel):
    vector_database: dict
    models: dict
    config: dict


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup"""
    global rag
    rag = MultimodalRAG(reset_db=False)
    print("RAG system initialized")


# API endpoints
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Multimodal RAG System API",
        "version": "1.0.0",
        "endpoints": {
            "index": "/index",
            "search": "/search",
            "stats": "/stats",
            "delete": "/delete/{source}",
            "reset": "/reset"
        }
    }


@app.post("/index", response_model=IndexResponse)
async def index_document(file: UploadFile = File(...)):
    """
    Index a document (text or image)
    
    Args:
        file: File to index
        
    Returns:
        Indexing result
    """
    try:
        # Save uploaded file
        file_path = config.UPLOAD_DIR / file.filename
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Index the document
        result = rag.index_document(str(file_path))
        
        return IndexResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index/directory")
async def index_directory(directory_path: str = Form(...)):
    """
    Index all supported files in a directory
    
    Args:
        directory_path: Path to directory
        
    Returns:
        Indexing results
    """
    try:
        result = rag.index_directory(directory_path)
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search for relevant documents
    
    Args:
        request: Search parameters
        
    Returns:
        Search results
    """
    try:
        results = rag.search(
            query=request.query,
            search_type=request.search_type,
            top_k=request.top_k,
            filter_source=request.filter_source
        )
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_results=len(results)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/context")
async def get_context(
    query: str,
    search_type: str = "text",
    top_k: int = 3
):
    """
    Get formatted context for RAG
    
    Args:
        query: Search query
        search_type: Type of search
        top_k: Number of context items
        
    Returns:
        Formatted context
    """
    try:
        context = rag.get_context(query, search_type=search_type, top_k=top_k)
        
        return {
            "query": query,
            "context": context
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/delete/{source:path}")
async def delete_document(source: str):
    """
    Delete a document from the index
    
    Args:
        source: Source path of document to delete
        
    Returns:
        Deletion result
    """
    try:
        result = rag.delete_document(source)
        return JSONResponse(content=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get system statistics
    
    Returns:
        System statistics
    """
    try:
        stats = rag.get_stats()
        return StatsResponse(**stats)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reset")
async def reset_system():
    """
    Reset the RAG system (delete all indexed documents)
    
    Returns:
        Reset confirmation
    """
    try:
        rag.reset()
        return {
            "success": True,
            "message": "System reset successfully"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "rag_initialized": rag is not None
    }


# Run server
if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=config.API_RELOAD
    )
