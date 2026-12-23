import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("plots",exist_ok=True)
s=pd.read_csv("results/fragility_summary.csv")
g=s.groupby(["model","condition"]).agg(
    n=("sample_id","size"),mean_FA=("fragility_area","mean"),median_FA=("fragility_area","median"),
    mean_FT=("fragility_threshold","mean"),median_FT=("fragility_threshold","median"),
    mean_confidence_drop=("confidence_drop","mean"),
    flip_rate=("prediction_flip_stage",lambda x:(x<13).mean())
).reset_index()
g.to_csv("results/analysis_condition_summary.csv",index=False)

for model in g.model.unique():
    d=g[g.model==model]
    plt.figure()
    plt.bar(d.condition,d.mean_FA)
    plt.xlabel("Condition"); plt.ylabel("Mean Fragility Area")
    plt.title(f"{model}: Fragility Area by Condition")
    plt.tight_layout(); plt.savefig(f"plots/{model.replace(' ','_').lower()}_fa_by_condition.png",dpi=300); plt.close()

    plt.figure()
    plt.bar(d.condition,d.mean_FT)
    plt.xlabel("Condition"); plt.ylabel("Mean Fragility Threshold")
    plt.title(f"{model}: Fragility Threshold by Condition")
    plt.tight_layout(); plt.savefig(f"plots/{model.replace(' ','_').lower()}_ft_by_condition.png",dpi=300); plt.close()

print(g.to_string(index=False))
print("Analysis complete. See results/ and plots/.")
