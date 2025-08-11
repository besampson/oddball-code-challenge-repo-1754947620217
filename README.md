# oddball-code-challenge-repo-1754947620217

# Coding Challenge

## Problem Description

You are tasked with creating a simplified AI-powered document search system that allows users to query a dataset of documents using natural language. The implementation should leverage a pre-trained transformer model (like BERT) to understand user queries and retrieve relevant documents based on their content. To simulate a production-ready AI/ML solution, your system must include functionalities for querying documents, returning relevant results, and displaying the results in a user-friendly manner.

## Requirements

1. **Document Storage**: Use a simple in-memory storage to hold a set of text documents. Each document should have a unique ID and a body of text.
2. **Query Handling**: Implement a function that takes a user query as input and uses a pre-trained transformer model to rank the documents based on relevance.
3. **User Interface**: Create a simple command-line interface (CLI) that allows users to input queries and view results.
4. **Documentation**: Provide clear documentation on how to set up and run your solution, including dependencies.
5. **Error Handling**: Implement appropriate error handling for invalid inputs and unexpected conditions.

## Technical Specifications

- **Language**: Python 3.x
- **Libraries**: 
  - Hugging Face Transformers (for the transformer model)
  - Scikit-learn (for simple text processing)
  - Flask (for creating a simple web interface, if desired)
- **Model**: Use a pre-trained model like `bert-base-uncased` from Hugging Face Transformers for embedding the documents and the queries.
- **Testing**: Include basic unit tests to verify the functionality of your query handling.

## Evaluation Criteria

- **Correctness**: The system should correctly retrieve and rank documents based on user queries.
- **Code Quality**: The code should be well-organized, readable, and follow Python best practices. Proper comments and documentation are required.
- **Functionality**: All specified functionalities must be implemented and work as expected.
- **Error Handling**: The system should gracefully handle errors and invalid inputs without crashing.
- **Innovation**: Creativity in the solution design and implementation will be considered positively.

## Submission Instructions

1. Fork the provided starter repository from GitHub.
2. Implement the solution according to the specifications above.
3. Create a README.md file that includes:
   - Instructions for setting up the project.
   - How to run the application and test it.
   - Any additional notes about your implementation choices.
4. Push your changes to your forked repository and submit a pull request to the original repository.

---

## Starter Code

Below is a starter code file that includes some intentional bugs and incomplete implementations for you to work with.

### `document_search.py`

```python
import os
from transformers import BertTokenizer, BertModel
import torch

class DocumentSearch:
    def __init__(self):
        self.documents = {}
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.model = BertModel.from_pretrained('bert-base-uncased')

    def add_document(self, doc_id, text):
        """Add a document to the storage."""
        self.documents[doc_id] = text

    def embed_documents(self):
        """Convert documents to embeddings."""
        embeddings = {}
        for doc_id, text in self.documents.items():
            inputs = self.tokenizer(text, return_tensors='pt')
            outputs = self.model(**inputs)
            embeddings[doc_id] = outputs.last_hidden_state.mean(dim=1)
        return embeddings

    def search(self, query):
        """Search for relevant documents based on a query."""
        query_embedding = self.embed_query(query)
        results = sorted(self.documents.items(), key=lambda x: self.similarity(query_embedding, x[1]), reverse=True)
        return results[:5]

    def embed_query(self, query):
        """Convert query to embedding."""
        inputs = self.tokenizer(query, return_tensors='pt')
        outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1)

    def similarity(self, embedding1, embedding2):
        """Calculate similarity between two embeddings."""
        return torch.cosine_similarity(embedding1, embedding2)  # Intentional bug: embedding2 should be an embedding, not text

# Example usage
if __name__ == "__main__":
    search_system = DocumentSearch()
    search_system.add_document(1, "The quick brown fox jumps over the lazy dog.")
    search_system.add_document(2, "Never gonna give you up, never gonna let you down.")
    print(search_system.search("quick fox"))  # Intentional bug: this should return relevant documents
```

### `requirements.txt`

```
transformers==4.29.0
torch==1.13.0
```

### `README.md`

```markdown
# Document Search AI

## Description
This is a simple AI-powered document search system using BERT to retrieve relevant documents based on user queries.

## Setup Instructions
1. Clone the repository.
2. Install the dependencies using `pip install -r requirements.txt`.
3. Run the application by executing `python document_search.py`.

## Usage
- Add documents using the `add_document` method.
- Search documents by calling the `search` method with a query string.
```

## Notes
- The provided code contains bugs and incomplete implementations. Your challenge is to debug and enhance the code to meet the requirements specified.
- Good luck!