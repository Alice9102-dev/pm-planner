"""Week 12: scenarios, baseline comparison, competency question."""
from agents import run, fcfs, load, G, M
for name,res in {"well stocked":(8,20,600),"normal":(3,4,200),"conflict":(1,1,60)}.items():
    res=dict(zip(["technicians","blade_sets","budget"],res)); out=run(load(),res)
    for method,(p,miss) in {"CP-SAT":(out["plan"],out["missed"]),"FCFS":fcfs(out["engines"],res)}.items():
        print(f"{name:13} {method:7} jobs={len(p):2} unmet={len(miss):2} late={sum(j['late'] for j in p)}")
q="SELECT ?t WHERE { :HPC_Degradation :addressedBy ?t }"
print("Tasks for HPC degradation:",[str(r[0]).split('#')[1] for r in G.query(q,initNs={"":M})])
G.serialize("ontology.ttl",format="turtle")

out=run(load(),{"technicians":3,"blade_sets":4,"budget":200})
urg={e["engine"]:e["urgency"] for e in out["engines"]}
for method,miss in {"CP-SAT":out["missed"],"FCFS":fcfs(out["engines"],{"technicians":3,"blade_sets":4,"budget":200})[1]}.items():
    print("normal, unmet by",method,[urg[i] for i in miss])

# Retrieval check: a result is relevant if it is about the right task. Labels come from how the documents were written.
from agents import retrieve, TOPICS
QUERIES={"Borescope":["how to inspect compressor blades","check blade erosion tip clearance","borescope safety checks"],
 "CompressorWash":["remove fouling recover efficiency","wash procedure steps","compressor wash duration"],
 "BladeReplacement":["replace the blade set","blade replacement parts information","change HPC blades after inspection"]}
p=[sum(d["task"]==t for d in retrieve(q,k=5))/5 for t,qs in QUERIES.items() for q in qs]
print(f"Precision@5 over {len(p)} queries (unfiltered): {sum(p)/len(p):.2f}")
