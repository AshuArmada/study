# selection sort algorithm implementation in Python
#it seleccts the largest element in the unsorted array and places it at the end of the sorted array
def swap(arr,first,last):
   temp=arr[first]
   arr[first]=arr[last]
   arr[last]=temp
def selection_sort(arr):
   #select the first  element as highest , update the actual max element as we traverse through the array then at the end swap the last elemet and the max element
    for i in range (len(arr)):
        max=0# the index of max element
        for j in range(len(arr)-i):
            if arr[j]>=arr[max]:
              max=j
        swap(arr,max,len(arr)-i-1)
      #why len(arr)-i-1 because in python loops run till 4 if the size in range is 4 , but for arr its the index and start from 0 and they are the absolute position so the len fucntion which give about the toal leng
    return arr
        
         

            
