One CSV per table: the weighted RDRs used in every experiment.
premise: attributes X of the rule X -> head (the rule predicts the head of a tuple as the most frequent value among the other tuples that agree with it on X)
condition: for a conditional RDR, the rule is restricted to the tuples with this attribute value
weight: w = (UCB(accuracy) - LCB(base_rate)) / (1 - LCB(base_rate)), 95% Wilson bounds
support: tuples for which a prediction is made; accuracy: leave-one-out accuracy p1 of the prediction; base_rate: chance level p0, the accuracy of the same predictions if the premise carried no information
