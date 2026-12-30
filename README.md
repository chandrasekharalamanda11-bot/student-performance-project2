# Student Academic Performance Prediction and Analysis System

## How to run (Python 3.10 or newer)
    pip install -r requirements.txt
    streamlit run app.py
The app opens at http://localhost:8501

## Files
- `app.py`   - user interface
- `linalg.py` - linear algebra functions
- `data.py`  - column names and sample data

## Syllabus mapping
| Module | Where it is used |
|---|---|
| 1. Vectors, scalars, NumPy | Student records as vectors; distance and cosine similarity |
| 2. Independence, basis, dimension | `basis_columns` removes dependent features |
| 3. Matrices | Student data matrix, X^T X |
| 4. Linear transformations, rank-nullity | Standardisation, 9D to 3D index transformation |
| 5. Linear systems | Gaussian elimination and Gauss-Seidel solve the prediction model |
| 6. Eigenvalues and eigenvectors | Performance patterns from the correlation matrix |
| 10. SVD | Dimensionality reduction |

## Notes
- Sample data is synthetic, so accuracy on it says nothing about real students.
- Data is kept only for the current session. Download the CSV to save it.
- CSV columns: Student_ID, Name, Maths, Physics, Programming, Electronics, English,
  Attendance, Assignment, Internal, Previous_Score, Final_Score (may be blank).
- To change subjects, edit `SUBJECTS` in `data.py`, then update the matrix T in `app.py`
  (it assumes 5 subjects).
