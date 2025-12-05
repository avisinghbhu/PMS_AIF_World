import google.generativeai as genai
import json
import typing_extensions as typing
import time
import re

class GeminiExtractor:
    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model_name = self._get_best_model()
        self.model = genai.GenerativeModel(self.model_name)

    def _get_best_model(self):
        """
        Dynamically finds the best available model that supports generateContent.
        Prioritizes 'flash' models, then 'pro'.
        """
        try:
            available_models = []
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    available_models.append(m.name)
            
            # Priority 1: Gemini 1.5 Flash
            for m in available_models:
                if 'gemini-1.5-flash' in m:
                    return m
            
            # Priority 2: Gemini 1.5 Pro
            for m in available_models:
                if 'gemini-1.5-pro' in m:
                    return m
                    
            # Priority 3: Gemini Pro (Legacy/Stable)
            for m in available_models:
                if 'gemini-pro' in m:
                    return m
            
            # Fallback: Return the first available one or default
            return available_models[0] if available_models else 'gemini-pro'
            
        except Exception as e:
            # If listing fails (e.g. network), fallback to a safe default
            return 'gemini-pro'

    def analyze_factsheet(self, text: str, retries: int = 3) -> dict:
        """
        Sends the factsheet text to Gemini API and expects a structured JSON response.
        Includes retry logic and schema validation.
        """
        
        prompt = f"""
        You are an expert financial analyst. Analyze the following text from a PMS/AIF factsheet.
        
        Your goal is to extract structured data for the following fields.
        If a value is not found, use null (not "N/A" or "Unknown").
        
        1. **General Info**:
           - "Strategy Name": Name of the fund/strategy.
           - "Benchmark Name": Name of the benchmark index (e.g., Nifty 50, BSE 500).
           - "Fund Manager": Name(s) of the fund manager(s).
           - "Reporting Date": The date of the factsheet (e.g., "31st March 2024", "April 2024").
           - "AUM": Assets Under Management (e.g., "500 Cr", "1200 Crores").
           - "PE Ratio": Price to Earnings ratio if available.
           
        2. **Return Classification** (Strict Definitions):
           - "Post Exp & Tax": Net of Expenses AND Net of Taxes.
           - "Post Exp, Pre Tax": Net of Expenses but Before Taxes.
           - "Gross Returns": Before any deductions.
           - "Post Exp & Pre Perf. Fees & Tax": Expenses deducted, but Performance Fees and Taxes NOT deducted.
           - "Post Exp & Tax and Pre Perf. Fee": Net of Expenses and Taxes, but Performance fee NOT deducted.
           
        3. **Performance**:
           - "Strategy Returns" & "Benchmark Returns": Extract values for 1M, 3M, 6M, 1Y, 2Y, 3Y, 5Y, 10Y, SI (Since Inception).
           - "Sub-Year Methodology": Are returns < 1 year "Absolute" or "Annualized"?
           
        4. **Portfolio Composition**:
           - "Market Cap Allocation": Percentage for Large Cap, Mid Cap, Small Cap, Cash.
           - "Sector Allocation": List of top sectors and their %.
           - "Top Holdings": List of top stocks and their %.
        
        Input Text:
        {text}
        
        Return the output strictly as a JSON object with this schema:
        {{
            "strategy_name": "String or null",
            "benchmark_name": "String or null",
            "fund_manager": "String or null",
            "reporting_date": "String or null",
            "aum": "String or null",
            "pe_ratio": "String or null",
            "classification": "String or null",
            "sub_year_methodology": "String or null",
            "strategy_returns": {{ "1M": "val", "3M": "val", "1Y": "val", "SI": "val", ... }},
            "benchmark_returns": {{ "1M": "val", "3M": "val", "1Y": "val", "SI": "val", ... }},
            "market_cap_allocation": {{ "Large Cap": "val", "Mid Cap": "val", "Small Cap": "val", "Cash": "val" }},
            "sector_allocation": [ {{ "sector": "Name", "percentage": "val" }}, ... ],
            "top_holdings": [ {{ "stock": "Name", "percentage": "val" }}, ... ],
            "reasoning": "Brief explanation of any ambiguities"
        }}
        """

        for attempt in range(retries):
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config={"response_mime_type": "application/json"}
                )
                
                # 1. Parse JSON
                try:
                    data = json.loads(response.text)
                except json.JSONDecodeError:
                    # Try to repair
                    repaired_text = self._repair_json(response.text)
                    data = json.loads(repaired_text)
                
                # 2. Validate Schema
                validated_data = self._validate_and_clean(data)
                return validated_data

            except Exception as e:
                if attempt == retries - 1:
                    return {"error": f"Failed after {retries} attempts: {str(e)}"}
                time.sleep(1) # Wait before retry
                
        return {"error": "Unknown error"}

    def _repair_json(self, text: str) -> str:
        """
        Simple heuristic to repair common JSON issues.
        """
        # Remove markdown code blocks if present
        text = re.sub(r'^```json\s*', '', text)
        text = re.sub(r'^```\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        return text.strip()

    def _validate_and_clean(self, data: dict) -> dict:
        """
        Validates structure and cleans data types.
        """
        required_keys = [
            "strategy_name", "benchmark_name", "fund_manager", 
            "reporting_date", "aum", "classification", 
            "strategy_returns", "benchmark_returns"
        ]
        
        # Ensure required keys exist
        for key in required_keys:
            if key not in data:
                data[key] = None
                
        # Clean Percentages in Returns
        for cat in ["strategy_returns", "benchmark_returns"]:
            if isinstance(data.get(cat), dict):
                for k, v in data[cat].items():
                    data[cat][k] = self._clean_number(v)
                    
        # Clean Allocations
        if isinstance(data.get("market_cap_allocation"), dict):
            for k, v in data["market_cap_allocation"].items():
                data["market_cap_allocation"][k] = self._clean_number(v)
                
        return data

    def _clean_number(self, val):
        """
        Standardizes number formats.
        """
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return val
        if isinstance(val, str):
            # Remove % and ,
            clean = val.replace('%', '').replace(',', '').strip()
            try:
                return float(clean)
            except ValueError:
                return val # Return original string if not a number (e.g. "N/A")
        return val
