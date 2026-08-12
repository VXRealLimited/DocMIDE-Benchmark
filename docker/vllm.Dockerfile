FROM vllm/vllm-openai:nightly

RUN pip install "transformers==5.12.0"
RUN pip install addict matplotlib