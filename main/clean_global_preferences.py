import json
import re
import os

# Input and Output files
INPUT_FILE = "global_preferences.jsonl"
OUTPUT_FILE = "global_preferences_cleaned.jsonl"

def clean_text(text):
    if not text:
        return ""
    # Remove any potential prompt leakage if it still exists in the text chunk
    # The prompt usually ends with "### Analysis (Output ONLY the formatted response):"
    
    analysis_marker = "### Analysis"
    if analysis_marker in text:
        text = text.split(analysis_marker)[-1]
        
    return text

def extract_sections(text):
    # Normalize
    text = clean_text(text)
    
    gp_core = ""
    gp_flex = ""
    
    # Regex for GP_CORE
    # Look for [GP_CORE] followed by content until [GP_FLEX]
    core_match = re.search(r"\[GP_CORE\](.*?)(?=\[GP_FLEX\]|$)", text, re.DOTALL | re.IGNORECASE)
    if core_match:
        content = core_match.group(1).strip()
        # Clean up bullet points to make it a nice list if needed, or keep raw
        # User requested: "·XXX；·XXX；" format. We try to preserve what the model output.
        # But we should remove leading/trailing newlines or "assistant" labels if any.
        content = re.sub(r"^assistant\s*", "", content, flags=re.IGNORECASE).strip()
        gp_core = content

    # Regex for GP_FLEX
    # Look for [GP_FLEX] followed by content until end of string
    flex_match = re.search(r"\[GP_FLEX\](.*)", text, re.DOTALL | re.IGNORECASE)
    if flex_match:
        content = flex_match.group(1).strip()
        gp_flex = content
        
    return gp_core, gp_flex

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found.")
        return

    print(f"Cleaning {INPUT_FILE}...")
    cleaned_count = 0
    error_count = 0
    
    with open(INPUT_FILE, 'r', encoding='utf-8') as fin, \
         open(OUTPUT_FILE, 'w', encoding='utf-8') as fout:
        
        for line_num, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                user_id = data.get('user_id')
                
                # Combine potentially fragmented content from the failed run
                # In the failed run, GP_FLEX likely captured the tail of the prompt + generation
                combined_text = (str(data.get('GP_CORE', '')) + "\n" + str(data.get('GP_FLEX', '')))
                
                gp_core, gp_flex = extract_sections(combined_text)
                
                # If extraction failed (empty), try to look at raw content aggressively
                if not gp_core and not gp_flex:
                    # Maybe it's just raw text in GP_FLEX?
                    gp_core, gp_flex = extract_sections(str(data.get('GP_FLEX', '')))

                new_entry = {
                    "user_id": user_id,
                    "GP_CORE": gp_core,
                    "GP_FLEX": gp_flex
                }
                
                fout.write(json.dumps(new_entry, ensure_ascii=False) + "\n")
                cleaned_count += 1
                
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON at line {line_num+1}")
                error_count += 1
                
    print(f"Done! Cleaned {cleaned_count} entries. Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
