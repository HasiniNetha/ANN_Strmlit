def get_risk(prob):

    if prob > 0.75:
        return "High Risk"

    elif prob > 0.40:
        return "Moderate Risk"

    return "Low Risk"