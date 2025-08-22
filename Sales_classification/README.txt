### Project: Classification with Decision Tree & Random Forest on Sales Dataset

#### Dataset

* File: `100_Sales.csv`
* Source: Kaggle (100 Sales Records Dataset)
* Rows: 100
* Columns: 11 (after cleaning → 9 usable features)
* Target: **Total Profit** (converted into classification:

  * `1 = High Profit`
  * `0 = Low Profit`)

#### Requirements

Make sure you have Python 3.x installed.
Install dependencies by running:

```bash
pip install pandas scikit-learn matplotlib numpy
```

#### How to Run in VS Code

1. Place both files in the same folder:

   * `100_Sales.csv`
   * `sales_decision_rf.py`

2. Open the folder in **VS Code**.

3. Open terminal in VS Code (`Ctrl + ~`) and run:

   ```bash
   python sales_decision_rf.py
   ```

#### What the Code Does

1. Loads and cleans the dataset (removes empty columns).
2. Encodes categorical columns (`Region`, `Country`, `Item_Type`, etc.).
3. Converts `Total Profit` into binary classification (High vs Low profit).
4. Splits data into **training (80%)** and **testing (20%)** sets.
5. Trains two models:

   * **Decision Tree Classifier** (max depth = 5)
   * **Random Forest Classifier** (100 trees, max depth = 7)
6. Evaluates accuracy, confusion matrix, and classification report.
7. Displays a **Decision Tree visualization**.

#### 📈 Output Example

* Accuracy of Decision Tree (~90%-95%).
* Accuracy of Random Forest (usually higher).
* Confusion Matrix & Classification Report.
* A plotted **Decision Tree** window.


#### 📝 Notes

* You can adjust the target column or classification threshold inside the script.
* Random Forest usually gives better accuracy than Decision Tree.
* If you want feature importance, modify the code to print `rf_model.feature_importances_`.
