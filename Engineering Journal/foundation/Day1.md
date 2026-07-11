Day01 Notes
Markdown (.md)

Full name:

Markdown

Purpose:

A lightweight text document format widely used by developers.

Common uses:

README files
Project documentation
Development notes
Technical blogs
GitHub project pages

Advantages:

Easy to write
Easy to read
Git friendly
Industry standard
Common Markdown Syntax
Heading 1
# Day01
Heading 2
## Python
List
- Python
- Git
- VS Code
Code Block
```python
print("Hello")
```
README.md

Purpose:

Project introduction document.

Usually contains:

Project description
Installation instructions
Usage instructions
Results and screenshots

Example:

README.md
Notes Folder

Purpose:

Store learning notes and development logs.

Structure:

notes

├── Day01.md
├── Day02.md
├── Day03.md

Benefits:

Easy review
Searchable
Git version controlled
Useful for interview preparation
Understanding .gitignore

Purpose:

Tell Git which files should NOT be tracked.

Folder Rule

Example:

venv/

Meaning:

Ignore the entire folder.

Folders usually end with:

/
File Rule

Example:

Thumbs.db

Meaning:

Ignore one specific file.

No trailing:

/

because it is a file.

Wildcard Rule

Example:

*.pyc

Meaning:

Ignore all files ending with:

.pyc

Examples:

main.pyc
train.pyc
test.pyc
Current .gitignore Explained
venv/

Ignore Python virtual environment.

pycache/

Ignore Python cache folders.

.ipynb_checkpoints/

Ignore Jupyter Notebook backup folders.

.vscode/

Ignore VS Code personal configuration.

*.pyc

Ignore compiled Python cache files.

.DS_Store

macOS system cache file.

Thumbs.db

Windows thumbnail cache file.

Git Workflow Learned Today
Step 1

Initialize repository:

git init
Step 2

Check status:

git status
Step 3

Add files to staging area:

git add .
Git File States
Untracked

Git sees the file but does not track it.

Staged

File is ready to be committed.

Created by:

git add .
Committed

File snapshot permanently stored in Git history.

Created by:

git commit
Day01 Final Progress

Completed:

Fixed Python installation issues
Learned PATH and environment variables
Learned PowerShell basics
Learned Python Launcher (py)
Learned Git basics
Created project structure
Created virtual environment
Activated and deactivated virtual environment
Created notes system
Learned Markdown
Learned .gitignore rules
Initialized Git repository
Added first files into Git staging area


-m → Module

-c → Command

--version → Show Version