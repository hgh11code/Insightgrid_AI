# Tool creation
import os

from crewai.tools import BaseTool

# Data validation for tool inputs
from crewai_tools import FileReadTool, DirectoryReadTool, TXTSearchTool, PDFSearchTool
from pydantic import BaseModel, Field
import PyPDF2

#Knowledge base file path

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TATA_MOTORS_PROFILE_PATH = os.path.join(BASE_DIR, "knowledge_base", "tata_motors_ev.txt")
MAHINDRA_PROFILE_PATH = os.path.join(BASE_DIR, "knowledge_base", "mahindra_ev.txt")

# 1. CompanyProfileTool
# 2. MarketSignalTool
# 3. RiskScoringTool
# 4. RecommendationBuilderTool


# ==============================
# Define Custom Tools
# ==============================

class CompanyProfileInput(BaseModel):
    company_name: str = Field(..., description="Name of the company to research")

class CompanyProfileTool(BaseTool):
    name: str = "Company Profile Tool"
    description: str = (
        "Provides a detailed company profile including business overview, "
        "EV strategy, strengths, and risks."
    )
    args_schema: type[BaseModel] = CompanyProfileInput

    def _run(self, company_name: str) -> str:
        company = company_name.lower()
        filename = None

        if "tata" in company:
            filename = TATA_MOTORS_PROFILE_PATH
        elif "mahindra" in company:
            filename = MAHINDRA_PROFILE_PATH

        if filename and os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                return f.read()
        else:
            return f"""
            No detailed predefined company profile found for {company_name}.
            Provide a general company overview, business segments, strengths, risks, and market position.
            """

class CompanySignalInput(BaseModel):
    company_name: str = Field(..., description="Name of the company to analyze")

class CompanySignalTool(BaseTool):
    name: str = "Company Signal Tool"
    description: str = (
        "Analyzes market signals for a given company, providing insights on performance, trends, and opportunities."
    )
    args_schema: type[BaseModel] = CompanySignalInput

    def _run(self, company_name: str) -> str:
        company = company_name.lower()
        filename = None
        if "tata" in company:
            
           filename = TATA_MOTORS_PROFILE_PATH

        elif "mahindra" in company:
            filename = MAHINDRA_PROFILE_PATH
        
        if filename and os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                return f.read()
            
        else:
            return f"""
            No detailed predefined recommendations found for {company_name}.
            Provide a general set of recommendations based on market analysis, trends, and company performance.
            """

class RiskScoringInput(BaseModel):
    company_name: str = Field(..., description="Name of the company to assess risk for")

class RiskScoringTool(BaseTool):
    name: str = "Risk Scoring Tool"
    description: str = (
        "Assesses the risk profile of a given company based on various factors."
    )
    args_schema: type[BaseModel] = RiskScoringInput

    def _run(self, company_name: str) -> str:
        company = company_name.lower()
        filename = None
        if "tata" in company:
            
           filename = TATA_MOTORS_PROFILE_PATH

        elif "mahindra" in company:
            filename = MAHINDRA_PROFILE_PATH
        
        if filename and os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                return f.read()
            
        else:
            return f"""
            No detailed predefined recommendations found for {company_name}.
            Provide a general set of recommendations based on market analysis, trends, and company performance.
            """

class RecommendationBuilderInput(BaseModel):
    company_name: str = Field(..., description="Name of the company to build recommendations for")

class RecommendationBuilderTool(BaseTool):
    name: str = "Recommendation Builder Tool"
    description: str = (
        "Builds personalized recommendations for a given company based on the analysis."
    )
    args_schema: type[BaseModel] = RecommendationBuilderInput

    def _run(self, company_name: str) -> str:
        company = company_name.lower()
        filename = None
        if "tata" in company:
            
           filename = TATA_MOTORS_PROFILE_PATH

        elif "mahindra" in company:
            filename = MAHINDRA_PROFILE_PATH
        
        if filename and os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                return f.read()
            
        else:
            return f"""
            No detailed predefined recommendations found for {company_name}.
            Provide a general set of recommendations based on market analysis, trends, and company performance."""

        
        
# Builtin Tools
# 1. FileReadTool
# 2. DirectoryReadTool
# 3. TXTSearchTool or RagTool
# 4. PDFSearchTool later if we add PDFs

class FileReadToolInput(BaseModel):
    file_path: str = Field(..., description="Path of the file to read")

class FileReadTool(BaseTool):
    name: str = "File Read Tool"
    description: str = "Reads the content of a specified file and returns it as text."
    args_schema: type[BaseModel] = FileReadToolInput

    def _run(self, file_path: str) -> str:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            return f"Error reading file {file_path}: {str(e)}"


class DirectoryReadToolInput(BaseModel):
    directory_path: str = Field(..., description="Path of the directory to list files from")

class DirectoryReadTool(BaseTool):
    name: str = "Directory Read Tool"
    description: str = "Lists all files in a specified directory and returns their names."
    args_schema: type[BaseModel] = DirectoryReadToolInput

    def _run(self, directory_path: str) -> str:
        try:
            files = os.listdir(directory_path)
            return "\n".join(files)
        except Exception as e:
            return f"Error reading directory {directory_path}: {str(e)}"


class TXTSearchToolInput(BaseModel):
    directory_path: str = Field(..., description="Directory containing .txt files to search")
    keyword: str = Field(..., description="Keyword to search for within the .txt files")

class TXTSearchTool(BaseTool):
    name: str = "TXT Search Tool"
    description: str = "Searches for a keyword in all .txt files within a directory and returns matching lines."
    args_schema: type[BaseModel] = TXTSearchToolInput

    def _run(self, directory_path: str, keyword: str) -> str:
        try:
            matching_lines = []
            for filename in os.listdir(directory_path):
                if filename.endswith('.txt'):
                    file_path = os.path.join(directory_path, filename)
                    with open(file_path, 'r', encoding='utf-8') as file:
                        for line in file:
                            if keyword.lower() in line.lower():
                                matching_lines.append(f"{filename}: {line.strip()}")
            return "\n".join(matching_lines) if matching_lines else f"No matches found for '{keyword}' in .txt files."
        except Exception as e:
            return f"Error searching in directory {directory_path}: {str(e)}"


class PDFSearchToolInput(BaseModel):
    directory_path: str = Field(..., description="Directory containing .pdf files to search")
    keyword: str = Field(..., description="Keyword to search for within the .pdf files")

class PDFSearchTool(BaseTool):
    name: str = "PDF Search Tool"
    description: str = "Searches for a keyword in all .pdf files within a directory and returns matching lines."
    args_schema: type[BaseModel] = PDFSearchToolInput

    def _run(self, directory_path: str, keyword: str) -> str:
        try:
            import PyPDF2
            matching_lines = []
            for filename in os.listdir(directory_path):
                if filename.endswith('.pdf'):
                    file_path = os.path.join(directory_path, filename)
                    with open(file_path, 'rb') as file:
                        reader = PyPDF2.PdfReader(file)
                        for page_num, page in enumerate(reader.pages):
                            text = page.extract_text()
                            if text and keyword.lower() in text.lower():
                                matching_lines.append(f"{filename} (Page {page_num + 1}): {text.strip()}")
            return "\n".join(matching_lines) if matching_lines else f"No matches found for '{keyword}' in .pdf files."
        except Exception as e:
            return f"Error searching in directory {directory_path}: {str(e)}"