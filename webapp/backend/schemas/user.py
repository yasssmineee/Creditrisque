"""schemas/user.py — Schémas Pydantic utilisateurs"""
from __future__ import annotations
from datetime import datetime
from typing import Optional
from pydantic import BaseModel, EmailStr


class UserLogin(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token:  str
    refresh_token: str
    token_type:    str = "bearer"
    user:          "UserOut"


class RefreshRequest(BaseModel):
    refresh_token: str


class UserOut(BaseModel):
    user_id:   int
    username:  str
    email:     str
    full_name: Optional[str]
    role_name: str
    is_active: bool
    last_login: Optional[datetime]

    class Config:
        from_attributes = True


class UserCreate(BaseModel):
    username:  str
    email:     EmailStr
    password:  str
    full_name: Optional[str] = None
    role_name: str


class UserUpdate(BaseModel):
    full_name: Optional[str] = None
    email:     Optional[EmailStr] = None
    is_active: Optional[bool] = None
    role_name: Optional[str] = None
