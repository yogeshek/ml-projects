"""
LLM-based denial classifier using Ollama
"""
import ollama
import pandas as pd
import os
import re

os.environ['OLLAMA_MODELS'] = r'D:\Ollama-models'


class OllamaDenialClassifier:
    """Denial classifier using local Ollama LLM"""

    def __init__(self, model: str = "llama3.2:1b"):
        self.model = model
        self.few_shot_examples = ""

    def build_few_shot(self, data, n_examples=10):
        """Build few-shot examples from training data"""
        examples = data.sample(n_examples, random_state=42)
        text = ""
        for _, row in examples.iterrows():
            text += f"""
Claim: CPT={row['CPT']}, DX1={row['DX1']}, Payer={row['PRIMARY_INSURANCE_NAME']}, Specialty={row['SPECIALTY']}, Charges={row['CHARGES']}
Result: {row['FIRST_DENIAL_MESSAGE']}
---"""
        self.few_shot_examples = text

    def predict(self, row) -> dict:
        """Predict denial for a single claim"""
        prompt = f"""You are a medical billing expert. Based on the claim details,
predict whether this claim will be Paid or Denied.
If denied, predict the exact denial reason.

Here are examples of past claims and their outcomes:
{self.few_shot_examples}

Now predict for this new claim:
CPT: {row['CPT']}
Diagnosis (DX1): {row['DX1']}
Payer: {row['PRIMARY_INSURANCE_NAME']}
Specialty: {row['SPECIALTY']}
Facility: {row['FACILITY_NAME']}
Modifier: {row['MODIFIER_1']}
Charges: {row['CHARGES']}
Units: {row['UNITS']}

Respond in this exact format:
Prediction: [Paid or the denial reason]
Confidence: [0-100]
Reason: [brief explanation]"""

        try:
            response = ollama.chat(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    'temperature': 0.1,
                    'num_predict': 150
                }
            )
            response_text = response['message']['content']
            return self._parse_response(response_text)

        except Exception as e:
            print(f"[ERROR] Prediction failed: {e}")
            return {'prediction': 'Paid', 'confidence': 50.0, 'reasoning': str(e)}

    def _parse_response(self, response_text: str) -> dict:
        """Parse LLM response"""
        response_lower = response_text.lower()

        prediction = 'Paid'
        lines = response_text.split('\n')
        for line in lines:
            if line.lower().startswith('prediction:'):
                prediction = line.split(':', 1)[1].strip()
                break

        confidence = 75.0
        conf_match = re.search(r'confidence:\s*(\d+)', response_lower)
        if conf_match:
            confidence = float(conf_match.group(1))

        reasoning = ""
        if 'reason:' in response_lower:
            parts = response_text.split('eason:', 1)
            if len(parts) > 1:
                reasoning = parts[1].strip()[:200]

        return {
            'prediction': prediction,
            'confidence': confidence,
            'reasoning': reasoning,
            'raw_response': response_text
        }


# ========== MAIN ==========
if __name__ == "__main__":
    data = pd.read_csv('Q1-JAN-2025.csv', low_memory=False)
    data['FIRST_DENIAL_MESSAGE'] = data['FIRST_DENIAL_MESSAGE'].fillna('Paid')

    # Initialize classifier
    classifier = OllamaDenialClassifier(model="llama3.2:1b")

    # Build few-shot examples from training data
    classifier.build_few_shot(data, n_examples=10)

    # Test on a small sample (LLM is slow)
    test_sample = data.sample(10, random_state=99)

    print(f"Testing Denial Classifier ({classifier.model})")
    print("=" * 70)

    correct = 0
    total = 0

    for idx, row in test_sample.iterrows():
        actual = row['FIRST_DENIAL_MESSAGE']
        result = classifier.predict(row)
        predicted = result['prediction']

        match = actual.lower().strip() == predicted.lower().strip()
        if match:
            correct += 1
        total += 1

        print(f"\nActual:     {actual}")
        print(f"Predicted:  {predicted}")
        print(f"Confidence: {result['confidence']}%")
        print(f"Reasoning:  {result['reasoning'][:100]}")
        print(f"Match:      {'YES' if match else 'NO'}")
        print("-" * 70)

    print(f"\nAccuracy: {correct}/{total} = {correct/total:.2%}")
