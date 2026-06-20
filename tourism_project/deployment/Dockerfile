# Use a minimal base image with Python 3.9 installed
FROM python:3.9

# Set the working directory inside the container to /app
WORKDIR /app

# Copy all files from the build context into the container's /app directory
COPY . .

# Install the Python dependencies listed in requirements.txt
RUN pip3 install -r requirements.txt

# Create a non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Copy the application files with the correct ownership
COPY --chown=user . $HOME/app

# Expose the default Streamlit port
EXPOSE 8501

# Run the Streamlit app, accessible externally
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false"]
