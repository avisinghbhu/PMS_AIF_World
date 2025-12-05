import re
from typing import Dict, List, Optional, Tuple
from classifier import ReturnClassifier, ReturnType, SubYearMethodology, ClassificationResult

class FactsheetProcessor:
    def __init__(self):
        self.classifier = ReturnClassifier()

    def process(self, text: str, pdf_obj=None) -> Dict:
        """
        Main processing pipeline executing the 4 algorithms.
        """
        # 1. Zone Segmentation
        zones = self._segment_zones(text)
        
        results = {
            "classification": None,
            "sub_year_methodology": None,
            "confidence": 0,
            "evidence": [],
            "methodology_trail": [],
            "performance_table": None
        }

        # --- Data Extraction ---
        if pdf_obj:
            results["performance_table"] = self._extract_table_from_pdf(pdf_obj)
            if results["performance_table"] is not None:
                results["methodology_trail"].append("Data Extraction: Table extracted from PDF.")
        
        if results["performance_table"] is None:
             # Fallback to text extraction if PDF table failed or input was text
             results["performance_table"] = self._extract_table_from_text(zones['table'])
             if results["performance_table"] is not None:
                results["methodology_trail"].append("Data Extraction: Table extracted from Text (Regex).")

        # --- Specific Metric Extraction ---
        if results["performance_table"]:
            metrics = self._extract_specific_metrics(results["performance_table"])
            if metrics:
                results["specific_metrics"] = metrics
                results["methodology_trail"].append("Data Extraction: Specific metrics (Strategy/Benchmark) identified.")

        # --- Algorithm 1: Disclaimer Priority Protocol ---
        # Scan footer/notes first. Logic: Text here overrides header.
        footer_classification = self.classifier.classify_return_type(zones['footer'], zone="Footer")
        if footer_classification.return_type != ReturnType.UNKNOWN:
            results["classification"] = footer_classification.return_type.value
            results["confidence"] = footer_classification.confidence
            results["evidence"].append(f"Footer Override: {footer_classification.evidence}")
            results["methodology_trail"].append("Algorithm 1: Disclaimer Priority applied (Footer match found).")
            
            # If we found it in the footer, we LOCK it (as per robust plan)
            # We still check other zones for completeness/audit, but this is the winner.
        
        # --- Algorithm 2: Header-Footnote Triangulation ---
        # Check header for symbols and link to footer
        header_classification = self.classifier.classify_return_type(zones['header'], zone="Header")
        
        # Check for symbols in header
        symbol_match = re.search(r"[\*\^\(1\)]", zones['header'])
        if symbol_match:
            symbol = symbol_match.group(0)
            # Look for this symbol in footer
            if symbol in zones['footer']:
                results["methodology_trail"].append(f"Algorithm 2: Triangulation - Symbol '{symbol}' found in Header and Footer.")
                # If we didn't already lock via Algo 1, we might use this connection
                # But Algo 1 already checked the footer text directly. 
                # This confirms the link if the footer text was found.
        
        if not results["classification"] and header_classification.return_type != ReturnType.UNKNOWN:
            results["classification"] = header_classification.return_type.value
            results["confidence"] = header_classification.confidence
            results["evidence"].append(f"Header Match: {header_classification.evidence}")
            results["methodology_trail"].append("Algorithm 2: Header match applied (No Footer override).")

        # --- Algorithm 3: Sub-Year Calculus ---
        # Analyze table/body for CAGR vs Absolute
        # We look for "CAGR" or "Absolute" near "< 1 Year" terms
        sub_year_meth = self.classifier.classify_sub_year_methodology(zones['table'])
        results["sub_year_methodology"] = sub_year_meth.value
        results["methodology_trail"].append(f"Algorithm 3: Sub-Year Calculus determined '{sub_year_meth.value}'.")

        # --- Algorithm 4: Conflict Resolution ---
        # If we still have no classification, check body
        if not results["classification"]:
            body_classification = self.classifier.classify_return_type(zones['body'], zone="Body")
            if body_classification.return_type != ReturnType.UNKNOWN:
                results["classification"] = body_classification.return_type.value
                results["confidence"] = body_classification.confidence
                results["evidence"].append(f"Body Match: {body_classification.evidence}")
                results["methodology_trail"].append("Algorithm 4: Fallback to Body text.")
            else:
                results["classification"] = "Unknown"
                results["methodology_trail"].append("Algorithm 4: No classification found in any zone.")

        return results

    def _extract_specific_metrics(self, table: List[List[str]]) -> Dict:
        """
        Extracts specific return metrics (1M, 3M, 1Y, etc.) for Strategy and Benchmark.
        """
        if not table or len(table) < 2:
            return None

        # 1. Identify Header Row & Map Columns
        header_row_idx = 0
        column_map = {} # {col_index: '1M'}
        
        # Standard periods to look for
        period_patterns = {
            '1M': [r'1\s*m', r'1\s*month'],
            '3M': [r'3\s*m', r'3\s*month'],
            '6M': [r'6\s*m', r'6\s*month'],
            '1Y': [r'1\s*y', r'1\s*year'],
            '2Y': [r'2\s*y', r'2\s*year'],
            '3Y': [r'3\s*y', r'3\s*year'],
            '5Y': [r'5\s*y', r'5\s*year'],
            '10Y': [r'10\s*y', r'10\s*year'],
            'SI': [r'since\s*inc', r'incept', r'si']
        }

        # Try to find the header row (usually first row, but could be second)
        # We look for a row that matches at least one period pattern
        for idx, row in enumerate(table[:3]): # Check first 3 rows
            row_text = [str(c).lower() for c in row if c]
            matches = 0
            temp_map = {}
            
            for col_idx, cell_text in enumerate(row):
                if not cell_text: continue
                cell_lower = str(cell_text).lower()
                
                for period, patterns in period_patterns.items():
                    for pattern in patterns:
                        if re.search(pattern, cell_lower):
                            temp_map[col_idx] = period
                            matches += 1
                            break
            
            if matches >= 2: # Good header candidate
                header_row_idx = idx
                column_map = temp_map
                break
        
        if not column_map:
            return None

        # 2. Identify Strategy & Benchmark Rows
        metrics = {'Strategy': {}, 'Benchmark': {}}
        
        for row in table[header_row_idx+1:]:
            if not row: continue
            
            # Convert row to string for keyword search
            row_str = " ".join([str(c).lower() for c in row if c])
            
            # Strategy Keywords
            if any(k in row_str for k in ['strategy', 'portfolio', 'fund', 'scheme']):
                # Avoid "Benchmark" if it appears in the same line (e.g. "Strategy vs Benchmark")
                # But usually Strategy row is distinct.
                # Let's assume if it doesn't say "Benchmark" or "Index" explicitly as the *main* label
                if not any(k in row_str for k in ['benchmark', 'nifty', 'bse', 'index']):
                     for col_idx, period in column_map.items():
                        if col_idx < len(row):
                            metrics['Strategy'][period] = row[col_idx]
            
            # Benchmark Keywords
            elif any(k in row_str for k in ['benchmark', 'nifty', 'bse', 'index', 's&p']):
                for col_idx, period in column_map.items():
                    if col_idx < len(row):
                        metrics['Benchmark'][period] = row[col_idx]

        return metrics

    def _extract_table_from_pdf(self, pdf_obj) -> Optional[List[List[str]]]:
        """
        Extracts the most likely performance table from a PDF object.
        """
        candidates = []
        for page in pdf_obj.pages:
            # Try different extraction strategies if needed, but default is usually okay
            tables = page.extract_tables()
            
            for table in tables:
                if not table or len(table) < 2: continue
                
                # Score this table
                score = 0
                
                # 1. Header Keyword Match (Check first 4 rows)
                keywords = ["strategy", "benchmark", "returns", "performance", "1m", "3m", "1y", "inception", "fund", "portfolio", "index", "period"]
                
                for i in range(min(4, len(table))):
                    row_text = " ".join([str(cell).lower() for cell in table[i] if cell]).strip()
                    match_count = sum(1 for k in keywords if k in row_text)
                    if match_count >= 1: # Even 1 strong keyword is a good sign
                        score += 5
                        if match_count >= 3:
                            score += 5 # Bonus for strong match
                
                # 2. Data Density (Check for numbers)
                num_count = 0
                total_cells = 0
                for row in table:
                    for cell in row:
                        if cell:
                            # Check for number pattern (with or without %)
                            # e.g. 12.5, -4.3, 10.00
                            if re.search(r'-?\d+\.\d+', str(cell)):
                                num_count += 1
                            total_cells += 1
                
                if total_cells > 0:
                    density = num_count / total_cells
                    if density > 0.2: # At least 20% of cells are numbers
                        score += 3
                
                if score > 0:
                    candidates.append((score, table))
        
        # Return the best candidate
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
            
        return None

    def _extract_table_from_text(self, text: str) -> Optional[List[List[str]]]:
        """
        Fallback: Tries to parse text lines that look like table rows.
        """
        rows = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line: continue
            
            # Relaxed Regex: Look for numbers with decimals, with optional %
            # e.g. 12.5, -1.2, 10.5%, (2.3)
            # We want lines that have MULTIPLE numbers.
            
            # Find all potential return values
            # Pattern: optional minus, digits, dot, digits, optional percent
            numbers = re.findall(r'-?\d+\.\d+(?:%)?', line)
            
            # Also check for integers if they are followed by %
            int_percents = re.findall(r'-?\d+%', line)
            
            total_matches = len(numbers) + len(int_percents)
            
            if total_matches >= 2:
                # This looks like a data row
                # Split by multiple spaces to try and preserve columns
                parts = re.split(r'\s{2,}', line)
                
                # If split didn't work well (single spaces), try to use the matches
                if len(parts) < 2:
                     parts = line.split() # Fallback to simple split
                
                rows.append(parts)
        
        return rows if rows else None

    def _segment_zones(self, text: str) -> Dict[str, str]:
        """
        Splits text into Header, Body, Table, Footer.
        Simple heuristic implementation.
        """
        # Normalize
        text = text.strip()
        lines = text.split('\n')
        total_lines = len(lines)
        
        # Heuristics
        header_end = min(10, int(total_lines * 0.15)) # First 15% or 10 lines
        footer_start = max(total_lines - 10, int(total_lines * 0.85)) # Last 15% or 10 lines
        
        # Look for specific keywords to define Footer start
        disclaimer_idx = -1
        for i, line in enumerate(lines):
            if "disclaimer" in line.lower() or "notes:" in line.lower():
                disclaimer_idx = i
                break
        
        if disclaimer_idx != -1:
            footer_start = disclaimer_idx

        header_text = '\n'.join(lines[:header_end])
        footer_text = '\n'.join(lines[footer_start:])
        
        # Everything else is Body/Table
        # We assume the table is in the middle
        middle_text = '\n'.join(lines[header_end:footer_start])
        
        return {
            "header": header_text,
            "body": middle_text, # Treating body and table as similar for now
            "table": middle_text,
            "footer": footer_text
        }
