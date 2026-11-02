import threading 
def task():
    print("task iis running ")
    a=10
    b=20
    c=a+b
    print("sum of a and b is ",c)

t1=threading.Thread(target=task)
t2=threading.Thread(target=task)
t3=threading.Thread(target=task)

t1.run()
print("task 1 is running")
t2.start()
print("task 2 is running")
t3.start()
print("task 3 is running")

# t1.join()
# print("task 1 is completed")
# t2.join()
# print("task 2 is completed")
# t3.join()
# print("task 3 is completed")

print("all tasks are completed")