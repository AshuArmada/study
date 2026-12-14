#in this the the max elemet floats to the top point with internal swaps
def bubble_sort(arr):
    swap_c=0
    for i in range (len(arr)-1):
        for j in range(len(arr)-i-1):
            if arr[j]>arr[j+1]:
                swap(arr,j,j+1)
                swap_c+=1
        if swap_c==0:
            return arr
    return arr            



def swap(arr,first,last):
   temp=arr[first]
   arr[first]=arr[last]
   arr[last]=temp