import traci

sumo_cmd = [
    r"C:\Program Files (x86)\Eclipse\Sumo\bin\sumo.exe",
    "-c",
    r"E:\bunny\MJ\sumo_config\grid.sumocfg"
]

traci.start(sumo_cmd)

edges = traci.edge.getIDList()
print("EDGES:\n", edges)

traci.close()