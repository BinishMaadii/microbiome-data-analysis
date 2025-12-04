
print("Assignment Number 2")


Variable_1 = ('ATG', 'CCC', 'TAA')

print('a:', Variable_1)

del Variable_1

#print('b:', Variable_1)

print("###   Code block 2 ####")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])


print("### Code Block 3###")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

Variable_1['proline'] = 'CCU'

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])

print("### Code Block 4###")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

Variable_1['alanine'] = ['GCU', 'GCC', 'GCA', 'GCG']

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])

print("d:", Variable_1['alanine'])

print ("valriable:", Variable_1)

print("### Code Block 5###")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

print(Variable_1)

#del Variable_1['proline']

#print("a:", Variable_1['methionine'])

#print("b:", Variable_1['proline'])

#print("c:", Variable_1['stop'])






print("### Code Block 6###")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

print(Variable_1)

#Variable_1.clear()

print(Variable_1)

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])



print("### Code Block 7###")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

print(Variable_1)

#del Variable_1

print(Variable_1)

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])





print("### Code Block 8###")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

print('a:', Variable_1.items())

print('b:', Variable_1.keys())

print('c:', Variable_1.values())

Variable_2 = Variable_1.copy()

print('d:', Variable_2)

print("copy", Variable_2.items())


####################################


print("### Code Block New 1 ###")

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

print(Variable_1)

#del Variable_1['proline']

print("a:", Variable_1['methionine'])
#if Variable_1[2] == ('proline'):
#    print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])


print ("### Code Block New 2 ###")


Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

Variable_1['alanine'] = ['GCU', 'GCC', 'GCA', 'GCG']

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])

print("d:", Variable_1['alanine'])


print ("### Code Block New 3 ###")


Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

Variable_1['proline'] = 'CCU'

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])


print ("### Code Block New 4 ###")

#Using the if statement. Test the presence of the GCG codon in the dictionary. Use the 'alanine' key.

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

Variable_1['alanine'] = ['GCU', 'GCC', 'GCA', 'GCG']

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])




print("d:", Variable_1['alanine'])

Variable_1 = {'methionine': 'AUG', 'proline': 'CCC', 'stop': 'UAA'}

Variable_1['alanine'] = ['GCU', 'GCC', 'GCA', 'GCG']

print("a:", Variable_1['methionine'])

print("b:", Variable_1['proline'])

print("c:", Variable_1['stop'])

print("d:", Variable_1['alanine'])

# In case you know the key 'alanine'
if 'GCG' in Variable_1['alanine']:
    print('YES')

print ("### Code Block New 5 ###")



print ("### Code Block New 6 ###")

print ("### I am writing here the loop and while loop for the range and the list range and how to use the loop for the list ######")

thename_of_myRange = range(1,6)# this will make the list of 1 to 6 and it would have the information automatically of the indices.

the_name_of_the_list = list(thename_of_myRange) # this will make the range of the list as a series,


for ind, integervalue in enumerate(thename_of_myRange):
    print("ind:    ", ind, "integervalue     :", integervalue)


print ("##### This is my another assignment #######")

bioDict = {'methionine': ['AUG'], 'proline': ['CCC'], 'stop': ['UAA']}

for keys, values  in (bioDict.items()):
  if keys == "proline":
        print("This is the index where proline is found", keys )#bioDict[values])


print("## len method #######")

bioDict = {'methionine': ['AUG'], 'proline': ['CCC', 'CCTT', 'CCA', 'CCG'], 'stop': ['UAA']}
for keys,values in (bioDict.items()):
    if keys == "proline":
        proline_found = bioDict[keys]
        print ("prline is found and it is present on that particular address        :",  proline_found, "and it has the lenght is equal to   :", len(proline_found))


bioDict = {'methionine': ['AUG'], 'proline': ['CCC', 'CCTT', 'CCA', 'CCG'], 'stop': ['UAA']}
for keys,values in (bioDict.items()):
    if keys == "proline":
        proline_found = bioDict[keys]
        print ("prline is found and it is present on that particular address        :",  proline_found, "and it has the lenght is equal to   :", len(proline_found))
for indexing, listvalue in enumerate(proline_found):
    print("this is the index values in the one list", indexing, "and I am trying to access the codon", listvalue)
    print("now I am trying to print the lenght of each nucleotide inside the codon", len(listvalue), "what is inside the list:  ", listvalue[0:])
 #   length_of_codon = len(listvalue)
 #   for listvalueindex in (listvalue):
 #     print("each nucleotide", listvalue[listvalueindex])


("#######  this is the last question of this assignment ###########")


bioDict = {'methionine': ['AUG'], 'proline': ['CCC', 'CCTT', 'CCA', 'CCG'], 'stop': ['UAA']}
for keys,values in (bioDict.items()):
    if keys == "proline":
        proline_found = bioDict[keys]
        print ("prline is found and it is present on that particular address        :",  proline_found, "and it has the lenght is equal to   :", len(proline_found))
for indexing, listvalue in enumerate(proline_found):
    print("this is the index values in the one list", indexing, "and I am trying to access the codon", listvalue)
    print("now I am trying to print the lenght of each nucleotide inside the codon", len(listvalue), "what is inside the list:  ", listvalue[0:])
 #   for indexinginlist in listvalue:
 #       if listvalue == "CCTT":
 #           foundindex = indexinginlist
 #           listvalue[foundindex] = "CCT"
 #           print ("the index is going to be printed now  :",  foundindex, " and the value at this found index is = ", listvalue[foundindex])

print("below is the code fom the solved example shared by the instructor")


print("Q: An error has been detected in the 'CCTT' codon inside the 'proline' key. How can this error be updated to 'CCT'?")

print("NOTE: Use enumerate() to get the index of each element to be easily updated.")





# Code

bioDict = {'methionine': ['AUG'], 'proline': ['CCC', 'CCTT', 'CCA', 'CCG'], 'stop': ['UAA']}

# Way 1 (Changing Specific element by its index)
bioDict = {'methionine': ['AUG'], 'proline': ['CCC', 'CCTT', 'CCA', 'CCG'], 'stop': ['UAA']}
print('Old Dict', bioDict)
keysList = bioDict.keys()
for var in keysList:
    if var == 'proline':
        for ind, codon in enumerate(bioDict[var]):
            if codon == 'CCTT':
                bioDict[var][ind] = 'CCT'
print('New Dict', bioDict)

# Way 2 (Changing the entire value)
bioDict = {'methionine': ['AUG'], 'proline': ['CCC', 'CCTT', 'CCA', 'CCG'], 'stop': ['UAA']}
print('Old Dict', bioDict)
keysList = bioDict.keys()
for var in keysList:
    if var == 'proline':
        bioDict['proline'] = ['CCC', 'CCT', 'CCA', 'CCG']
print('New Dict', bioDict)




  #      print("now I am going to print the Nucleotide of the codon proline", )



