import matplotlib.pyplot as plt
def plot(scores,path):
    plt.hist(scores,bins=40)
    plt.savefig(path)
    plt.close()
