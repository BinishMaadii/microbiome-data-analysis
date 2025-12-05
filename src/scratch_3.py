from Bio import Entrez # Entrez searches in NCBI
Entrez.email = 'lm296@uni-heidelberg.de'
record = Entrez.read(Entrez.einfo())
print(type(record)) # this will show the type of the information we just have accessed. and I can see it is dictionary type
print("the keys are :",record.keys()) # key is a function to handle the kind of the initial reference values
print("now I am going to write the values of the keys   :", record['DbList'])
print("now to write the values for the keys", "\n".join(sorted(record['DbList'])))

print("##### now I have entered into one of the databases #######")
#record = Entrez.read(Entrez.einfo(db='genome')) # einfo gives the information in the dictionary format
#print(type(record)) # this will show the type of the information we just have accessed. and I can see it is dictionary type
#print("the keys are :", record.keys()) # key is a function to handle the kind of the initial reference values
#print("now I am going to write the values of the keys   :", record['DbInfo'])
#print("now to write the values for the keys", "\n".join(sorted(record['DbInfo']))) # join is the fuction that converts the values which are in the form of list to a string form.
#print("now I am writing the values ", record['DbInfo'].keys())#, "leng", len(record['DbInfo'].keys()))
#print("now entering in the loop to check the details")
#for key in record['DbInfo'].keys():
#    print("key is :", record['DbInfo'][key])


print("   #  spelling checking here   #### ")

accessing_information = Entrez.read(Entrez.espell(dbb = 'gene', term = 'biopython'))
print(type(accessing_information))
print(accessing_information.keys())
for key in accessing_information.keys():
    print( key, " : ", accessing_information[key])



print ("### An new assignment #######")
sciNames = ['Bos gaurus', 'Antelope cervicapra', 'Gazella bennettii', 'Boselaphus tragocamelus', 'Canis lupus', 'Panthera leo', 'Elephas maximus', 'Equus africanus', 'Panthera pardus', 'Cervus canadensis', 'Pavo cristatus', 'Grus leucogeranus', 'Vulpes vulpes', 'Rhinoceros unicornis', 'Panthera Tigris', 'Crocodylus palustris', 'Gavialis gangeticus', 'Equus caballus', 'Equus quagga', 'Babalus bubalis', 'Sus scrofa', 'Camelus dromedaries', 'Giraffa camelopardalis ', 'Hemidactylus flaviviridis', 'Hippopotamus amphibius', 'Macaca mulatta', 'Canis lupus', 'Felis domesticus', 'Acinonyx jubatus', 'Rattus rattus', 'Mus musculus', 'Oryctolagus cuniculus', 'Bubo virginianus', 'Passer domesticus', 'Corvus splendens', 'Acridotheres tristis', 'Psittacula eupatria', 'Molpastes cafer', 'Eudynamis scolopaccus', 'Columba livia', 'Naja naja', 'Ophiophagus hannah', 'Hydrophiinae ', 'Python molurus', 'Ptyas mucosa']
retreiving_information = Entrez.read(Entrez.espell(ddb = 'taxonomy', term ))