import time
import pathlib
import json
import re

try:
    from google import genai
    from google.genai import types as genai_types, types
    from google.oauth2 import service_account
    import google.auth.transport.requests
except ImportError as e:
    raise ImportError(
        "Google GenAI SDK not installed. Run: pip install google-genai google-auth"
    ) from e


GENERATION_CONFIG = {
    "temperature": 0,
    "max_output_tokens": 65536,  
}

INTRO_PROMPT = """
You are an expert thermal interface materials (TIM) datasheet parser. 
You are to parse the attached PDF datasheet.
The product you are to parse is {product}.
"""


WARM_UP_PROMPT = """

Parse the data in the attached PDF related to {product} and provide a one paragraph summary. There are three types of data:
- "string" → a single block of text. "data" is a plain string.
- "list"   → bullet points or enumerated items with no columns. "data" is an array of strings.
- "table"  → structured data with rows and columns (e.g. a specs table). "data" is an array of objects,
             where each object represents one row. The keys are the column names you read from the table.
             Do NOT force a fixed set of keys — use whatever columns are actually in the table.

"""

TEXT_DESCRIPTION_PROMPT = """
You are find the "Characteristics" under "Constructions" for {product} of dataType "string". Return a string or null if not found.
"""

TEXT_ATTRIBUTE_PROMPT = """
You are to extract data of dataType 'string' and 'list'. Do not extract any of type 'table': 

General rules for extracting string attributes:
1. Extract at minimum if they exist: FEATURES, RECOMMENDED APPLICATION, and HANDLING NOTES.
2. Also extract ANY other sections you find (e.g. Storage, Shelf Life, Compliance, Overview, Ordering Info).
3. Clean up PDF text artifacts (stray line breaks inside values, superscripts on separate lines).
4. Return null for any field you cannot determine — never guess or invent data.

Return a JSON object containing an array with all attributes with the following format
[
    {{
      "attributeName": "<section name, e.g. FEATURES, RECOMMENDED APPLICATION, HANDLING NOTES, Properties, Storage, Compliance, etc.>",
      "dataType": "string",
      "data": <the string data extracted for this attribute>
    }},
    ...
]
"""

TABLES_PROMPT = """
You are to extract data of dataType 'table' for product {product} and return a JSON object.
The JSON object should be an array where each element is a table withthe following format.
[
    {{
      "attributeName": "<table name, e.g. THERMAL RESISTANCE, COMPRESSION FORCE, TYPES AND CONFIGURATION, etc.>",
      "dataType": 'table',
      "data": <table rows>
    }},
    ...
]


General rules:
1. Always try to extract at minimum the table: THERMAL RESISTANCE, COMPRESSION FORCE, or TYPES AND CONFIGURATION if they exist.
2. Extract other tables such as DURABILITY if the specimen is {product}

3. For table rows:
   - Use the actual column headers from the datasheet as keys (translated to English if needed).
   - For numeric values, always add two extra keys alongside the raw string value:
       "value_min": <number or null>
       "value_max": <number or null>
     - Range like "0.5~5.0" or "0.5-5.0" → value_min: 0.5, value_max: 5.0
     - Inequality like "≥13" → value_min: 13, value_max: null
     - Inequality like "<1"  → value_min: null, value_max: 1
     - Single number "3.5"   → value_min: 3.5, value_max: 3.5
     - Scientific "4 x 10^13" → value_min: 4e13, value_max: 4e13
     - Non-numeric ("Green", "V-0") → omit value_min and value_max entirely

4. Clean up PDF text artifacts (stray line breaks inside values, superscripts on separate lines).
5. Return null for any field you cannot determine — never guess or invent data.
"""


JSON_OUTPUT_TEMPLATE = """
{
    "model_id": "{product}",
    "description": "{description}",
    "attributes": [
        {text_and_list},
        {tables}
    ]
}
"""


def init_gemini(key_file: str, project: str, region: str, api_key: str | None = None) -> genai.Client:
    """Initialise the Google GenAI client.

    Two modes:
      - api_key provided → Google AI Studio (free tier, good for dev/preview)
      - no api_key       → Vertex AI via service account (production, billed)
    """
    if api_key:
        return genai.Client(
            api_key=api_key,
            vertexai=False)

    credentials = service_account.Credentials.from_service_account_file(
        key_file,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )
    credentials.refresh(google.auth.transport.requests.Request())
    return genai.Client(
        vertexai=False,
        project=project,
        location=region,
        credentials=credentials,
    )


def parse_json(text):
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text.strip())
        if fence_match:
            cleaned = fence_match.group(1).strip()
        else:
            cleaned = re.sub(r"^```[\w-]*\s*", "", text.strip(), flags=re.MULTILINE)
            cleaned = re.sub(r"```\s*$", "", cleaned.strip(), flags=re.MULTILINE)
            cleaned = cleaned.strip()

        return cleaned
    

def extract_with_gemini(client: genai.Client, model: str, products_pdf: str, products: list[str]):

    uploaded_file = client.files.upload(
        file = pathlib.Path(products_pdf),
        config = {"mime_type": "application/pdf"}
    )

    # Wait for the file to finish processing
    while uploaded_file.state.name == "PROCESSING":
        time.sleep(2)
        uploaded_file = client.files.get(name=uploaded_file.name)
    
    if uploaded_file.state.name != "ACTIVE":
        raise RuntimeError(f"File failed to process: {uploaded_file.state.name}")

    token_usage = {
            "input_tokens":  0,
            "output_tokens": 0,
            "cached_tokens": 0,
    }

    def add_usage(response):
        usage = getattr(response, "usage_metadata", None)
        token_usage["input_tokens"] += getattr(usage, "prompt_token_count",     0) or 0
        token_usage["output_tokens"] += getattr(usage, "candidates_token_count", 0) or 0
        token_usage["cached_tokens"] += getattr(usage, "cached_content_token_count", 0) or 0

    for product in products:

        start_time = time.perf_counter()

        chat = client.chats.create(
            model = model,
            history = [
                {
                    "role": "user",
                    "parts": [
                        types.Part.from_uri(file_uri=uploaded_file.uri, mime_type="application/pdf",), 
                        types.Part.from_text(text = INTRO_PROMPT.format(product = product))
                        ]
                },
                {
                    "role": "model",
                    "parts": [types.Part.from_text(text = "Understood. I am an expert thermal interface materials (TIM) datasheet parser. "
                    f"I am to parse the product {product} from the attached data sheet")]
                }
            ],
            config=genai_types.GenerateContentConfig(**GENERATION_CONFIG),

        )

        ## first run warm_up:
        warm_up_response = chat.send_message(WARM_UP_PROMPT.format(product=product))
        add_usage(warm_up_response)
        warm_up_response_text = parse_json(warm_up_response.text)

        ## now get description:
        description_response = chat.send_message(TEXT_DESCRIPTION_PROMPT.format(product=product))
        add_usage(description_response)
        description_response_text = parse_json(description_response.text) ## is string

        ## now get text attribute:
        text_attribute_response = chat.send_message(TEXT_ATTRIBUTE_PROMPT.format(product=product))
        add_usage(text_attribute_response)
        text_attribute_response_text = parse_json(text_attribute_response.text)
        text_attribute_response_text = text_attribute_response_text[1:-1]
        text_attribute_response_text = text_attribute_response_text.strip()

        ## now get table attribute:
        table_attribute_response = chat.send_message(TABLES_PROMPT.format(product=product))
        add_usage(table_attribute_response)
        table_attribute_response_text = parse_json(table_attribute_response.text)
        table_attribute_response_text = table_attribute_response_text[1:-1]
        table_attribute_response_text = table_attribute_response_text.strip()
        #print(table_attribute_response_text)

        end_time = time.perf_counter()

        output = (JSON_OUTPUT_TEMPLATE
            .replace("{product}", product)
            .replace("{description}", description_response_text)
            .replace("{text_and_list}", text_attribute_response_text)
            .replace("{tables}", table_attribute_response_text)
        )
        #print(output)

        print("============= Total Cost =============")
        print(f"Input tokens: {token_usage["input_tokens"]}")
        print(f"Output tokens: {token_usage["output_tokens"]}")
        print(f"Cached tokens: {token_usage["cached_tokens"]}")
        print(f"Took {end_time - start_time} seconds")

        with open(f"{product}_parsed.json", "w", encoding="utf-8") as output_json_file:
            output_json_file.write(output)



if __name__ == "__main__":

    """
        1. Provide the path to the PDF file in product_pdf_path
        2. list the products in the pdf file in products

        The script will output for each product
        1. The token count
        2. The time it took
        3. A parsed file of product_name_parsed.json
    """

    
    GCP_KEY_FILE=""
    GCP_PROJECT=""
    GCP_REGION="us-central1"
    GEMINI_MODEL="gemini-2.5-flash"
    API_KEY="" ## API key for Gemini

    client = init_gemini(GCP_KEY_FILE, GCP_PROJECT, GCP_REGION, API_KEY)
    product_pdf_path = "" ##
    products = ['']
    extract_with_gemini(client=client, products_pdf=product_pdf_path, products=products,model= GEMINI_MODEL)
    
