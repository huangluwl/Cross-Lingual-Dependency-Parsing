class cacheManager:
    """缓存管理类，负责初始化和管理缓存数组"""
    
    def __init__(self, size=2009):
        # 使用Python列表初始化，所有值为-1
        self.cache_array = [None] * size
        self.size = size
    
    def get_value(self, index):
        # print("value",self.cache_array[index])
        # print("get_value",index)
        # print("size",self.size)

        """
        根据索引获取值
        
        Args:
            index: 索引位置
        Returns:
            缓存中的值
        """
        if index < 0 or index >= self.size:
            raise IndexError(f"索引 {index} 超出范围 [0, {self.size-1}]")
        return self.cache_array[index]
    
    def update_value(self, index, new_value=None):
        """
        根据索引更新值
        如果该位置为-1，则填入新值；否则返回现有值
        
        Args:
            index: 索引位置
            new_value: 当需要更新时使用的新值
        """
        self.cache_array[index] = new_value
        # print(f"更新缓存: index={index}, value={new_value}")