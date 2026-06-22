"""
bmi_calculator.py
------------------
Utility functions to calculate BMI (Body Mass Index) and classify it
into standard medical categories.
"""


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    """
    Calculate BMI using the standard formula:
        BMI = Weight (kg) / (Height (m))^2

    Parameters
    ----------
    weight_kg : float
        Patient's weight in kilograms.
    height_cm : float
        Patient's height in centimeters.

    Returns
    -------
    float
        BMI value rounded to 2 decimal places.
    """
    if height_cm <= 0:
        raise ValueError("Height must be greater than 0.")

    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    return round(bmi, 2)


def classify_bmi(bmi: float) -> str:
    """
    Classify BMI into standard medical categories.

    Categories
    ----------
    Underweight : BMI < 18.5
    Normal      : 18.5 <= BMI < 25
    Overweight  : 25 <= BMI < 30
    Obese       : BMI >= 30
    """
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


def bmi_status_icon(bmi: float) -> str:
    """Return a color-coded emoji indicator for the BMI value."""
    if 18.5 <= bmi < 25:
        return "🟢"
    elif 25 <= bmi < 30:
        return "🟡"
    else:
        return "🔴"


if __name__ == "__main__":
    # Quick manual test
    sample_bmi = calculate_bmi(58, 165)
    print(f"BMI: {sample_bmi} -> {classify_bmi(sample_bmi)} {bmi_status_icon(sample_bmi)}")
