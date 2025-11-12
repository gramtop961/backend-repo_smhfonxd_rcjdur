"""
Database Schemas

Define your MongoDB collection schemas here using Pydantic models.
These schemas are used for data validation in your application.

Each Pydantic model represents a collection in your database.
Model name is converted to lowercase for the collection name:
- User -> "user" collection
- Product -> "product" collection
- BlogPost -> "blogs" collection
"""

from pydantic import BaseModel, Field
from typing import Optional, List

# Example schemas (replace with your own):

class User(BaseModel):
    """
    Users collection schema
    Collection name: "user" (lowercase of class name)
    """
    name: str = Field(..., description="Full name")
    email: str = Field(..., description="Email address")
    address: str = Field(..., description="Address")
    age: Optional[int] = Field(None, ge=0, le=120, description="Age in years")
    is_active: bool = Field(True, description="Whether user is active")

class Product(BaseModel):
    """
    Products collection schema
    Collection name: "product" (lowercase of class name)
    """
    title: str = Field(..., description="Product title")
    description: Optional[str] = Field(None, description="Product description")
    price: float = Field(..., ge=0, description="Price in dollars")
    category: str = Field(..., description="Product category")
    in_stock: bool = Field(True, description="Whether product is in stock")

# Multi-agent research assistant schemas

class Document(BaseModel):
    """
    Documents collected by the research assistant
    Collection name: "document"
    """
    source_type: str = Field(..., description="'url' or 'text'")
    url: Optional[str] = Field(None, description="Source URL if provided")
    content: str = Field(..., description="Raw text content")
    summary: Optional[str] = Field(None, description="Short summary of the content")

class Conversation(BaseModel):
    """
    Q/A conversations and agent steps
    Collection name: "conversation"
    """
    question: str = Field(..., description="User's question")
    answer: Optional[str] = Field(None, description="Final answer text")
    steps: List[dict] = Field(default_factory=list, description="Agent reasoning steps")
    sources: List[str] = Field(default_factory=list, description="IDs of documents used")

# Note: The Flames database viewer will automatically:
# 1. Read these schemas from GET /schema endpoint
# 2. Use them for document validation when creating/editing
# 3. Handle all database operations (CRUD) directly
# 4. You don't need to create any database endpoints!
